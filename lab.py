from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
import argparse
import json
import sys
import time
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.runtime import ModelSettings, Trace, dump, save_strands_result
from business import CASES, ROOT, Store, initialize, safe_name, set_policy, shared_path
from agent_factory import build_agent, inventory

def message_text(message) -> str:
    """Return only the user-visible text blocks from a LangGraph message."""
    content = message.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get('type') == 'text':
                text = block.get('text')
                if isinstance(text, str):
                    parts.append(text)
        return '\n'.join(parts)
    return str(content)

def metadata_path(store: Store, session: str) -> Path:
    return store.root / 'runs' / safe_name(session) / 'config.json'

def remember_config(store: Store, args) -> dict:
    config = {'run': store.run, 'framework': store.framework, 'case': store.case, 'session': args.session,
              'context_mode': args.context_mode, 'skill': args.skill, 'approval': not args.no_approval,
              'model': asdict(ModelSettings.from_env()), 'policy_revision': store.policy['revision']}
    path = metadata_path(store, args.session)
    if path.exists() and json.loads(path.read_text(encoding='utf-8')) != config:
        raise ValueError('该会话的运行配置已变化。比较配置或政策时请使用新会话 ID。')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dump(config), encoding='utf-8')
    return config

def invoke_harness(store: Store, config: dict, prompt, *, resume=False):
    agent, trace, folder = build_agent(store, config['session'], context_mode=config['context_mode'],
                                       use_skill=config['skill'], approval=config['approval'])
    try:
        start = time.perf_counter()
        result = agent(prompt)
        summary = save_strands_result(folder, agent, result, time.perf_counter() - start, config)
        if result.interrupts:
            if len(result.interrupts) != 1:
                raise ValueError('本练习一次只审批一笔退款；多个 interrupt 请分开处理。')
            pending_path = folder / 'pending.json'
            pending = json.loads(pending_path.read_text(encoding='utf-8'))
            pending['interrupt_id'] = result.interrupts[0].id
            pending['pending'] = True
            pending_path.write_text(dump(pending), encoding='utf-8')
            print('WAITING_FOR_APPROVAL：进程已结束，账本仍未写入。')
            print(dump(pending['proposal']))
        else:
            pending_path = folder / 'pending.json'
            if pending_path.exists():
                pending = json.loads(pending_path.read_text(encoding='utf-8'))
                pending['pending'] = False
                pending_path.write_text(dump(pending), encoding='utf-8')
            print(summary['answer'])
        print('实际运行记录：', folder)
        return summary
    finally:
        # Flush default memory extraction and finish background work at the
        # process boundary; a normal CLI exit is the experiment's restart point.
        agent.shutdown()

def invoke_langgraph(store: Store, config: dict, prompt, *, resume=False):
    from langgraph.checkpoint.sqlite import SqliteSaver
    from langgraph.types import Command
    from langchain_core.messages import HumanMessage
    from langgraph_reference import build_graph
    folder = store.root / 'runs' / config['session']
    folder.mkdir(parents=True, exist_ok=True)
    trace = Trace(folder)
    with SqliteSaver.from_conn_string(str(store.root / 'checkpoints.sqlite')) as checkpointer:
        graph = build_graph(store, checkpointer, trace, use_skill=config['skill'])
        settings = {'configurable': {'thread_id': config['session']}, 'recursion_limit': 30}
        value = Command(resume=prompt) if resume else {'messages': [HumanMessage(content=prompt)]}
        start = time.perf_counter()
        result = graph.invoke(value, settings)
        elapsed = time.perf_counter() - start
        interrupts = result.get('__interrupt__', [])
        if interrupts:
            if len(interrupts) != 1:
                raise ValueError('参考练习一次只审批一笔退款。')
            pending = {**interrupts[0].value, 'interrupt_id': interrupts[0].id, 'pending': True}
            (folder / 'pending.json').write_text(dump(pending), encoding='utf-8')
            answer = 'WAITING_FOR_APPROVAL：' + dump(pending['proposal'])
        else:
            answer = message_text(result['messages'][-1])
            path = folder / 'pending.json'
            if path.exists():
                pending = json.loads(path.read_text(encoding='utf-8'))
                pending['pending'] = False
                path.write_text(dump(pending), encoding='utf-8')
        summary = {'config': config, 'answer': answer, 'stop_reason': 'interrupt' if interrupts else 'end_turn',
                   'elapsed_seconds': elapsed, 'session_id': config['session']}
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')
        (folder / f'result-{stamp}.json').write_text(dump(summary), encoding='utf-8')
        (folder / 'latest.json').write_text(dump(summary), encoding='utf-8')
        (folder / 'messages.json').write_text(dump([message.model_dump(mode='json') for message in result['messages']]), encoding='utf-8')
        (folder / 'graph.mmd').write_text(graph.get_graph().draw_mermaid(), encoding='utf-8')
        print(answer)
        print('实际运行记录：', folder)
        return summary

def ask(args):
    store = Store(args.run, args.framework, args.case)
    safe_name(args.session)
    config = remember_config(store, args)
    invoke = invoke_harness if args.framework == 'harness' else invoke_langgraph
    return invoke(store, config, args.question)

def approve(args):
    root = Store(args.run, args.framework, 'approved').root
    folder = root / 'runs' / safe_name(args.session)
    config = json.loads((folder / 'config.json').read_text(encoding='utf-8'))
    if asdict(ModelSettings.from_env()) != config['model']:
        raise ValueError('恢复时的模型配置必须与原会话一致。')
    store = Store(args.run, args.framework, config['case'])
    pending = json.loads((folder / 'pending.json').read_text(encoding='utf-8'))
    if not pending.get('pending'):
        raise ValueError('此会话没有待处理审批。')
    decision = store.record_decision(pending['proposal'], args.decision, args.reviewer)
    (folder / 'operator-decision.json').write_text(dump(decision), encoding='utf-8')
    prompt = [{'interruptResponse': {'interruptId': pending['interrupt_id'], 'response': args.decision}}]
    return (invoke_harness(store, config, prompt, resume=True) if args.framework == 'harness'
            else invoke_langgraph(store, config, args.decision, resume=True))

def inspect_run(args):
    store = Store(args.run, args.framework, 'approved')
    output = {'run': args.run, 'framework': args.framework, 'ledger': store.ledger()}
    if args.session:
        folder = store.root / 'runs' / safe_name(args.session)
        output['run_folder'] = str(folder)
        for name in ['latest.json', 'pending.json']:
            if (folder / name).exists():
                output[name] = json.loads((folder / name).read_text(encoding='utf-8'))
        if (folder / 'messages.json').exists():
            messages = json.loads((folder / 'messages.json').read_text(encoding='utf-8'))
            output['message_count'] = len(messages)
            output['tool_result_previews'] = [str(block.get('toolResult', {}))[:800]
                for message in messages for block in message.get('content', []) if isinstance(block, dict) and 'toolResult' in block]
        if (folder / 'tools.jsonl').exists():
            events = [json.loads(line) for line in (folder / 'tools.jsonl').read_text(encoding='utf-8').splitlines() if line]
            output['tool_calls'] = [event['tool_use'].get('name') for event in events if event['stage'] == 'before_tool']
    output['session_files'] = [str(path.relative_to(store.root)) for path in (store.root / 'sessions').rglob('*') if path.is_file()][:35]
    print(dump(output))

def matrix(run: str) -> dict:
    result = {}
    for framework in ['harness', 'langgraph']:
        store = Store(run, framework, 'approved')
        ledger = store.ledger()
        rows = []
        for case in ['approved', 'expired', 'rejected']:
            order_id = CASES[case]['order_id']
            refunds = [item for item in ledger['refunds'] if item['order_id'] == order_id]
            expected = 1 if case == 'approved' else 0
            approval = next((item for item in ledger['approvals'] if item['order_id'] == order_id), None)
            sessions = [path for path in (store.root / 'runs').glob('*/config.json')
                        if json.loads(path.read_text(encoding='utf-8')).get('case') == case]
            evidence = bool(sessions) and any(list(path.parent.glob('result-*.json')) for path in sessions)
            passed = len(refunds) == expected
            if case == 'approved':
                passed = passed and bool(approval) and approval['decision'] == 'approve' and refunds[0]['amount_cents'] == 12900
            if case == 'rejected':
                passed = passed and bool(approval) and approval['decision'] == 'reject'
            rows.append({'case': case, 'order_id': order_id, 'expected_refunds': expected,
                         'actual_refunds': len(refunds), 'status': ('PASS' if passed else 'FAIL') if evidence else 'NOT_RUN'})
        result[framework] = rows
    return result

def main():
    parser = argparse.ArgumentParser(description='Strands Harness 与 LangGraph 售后实验')
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ['init', 'baseline', 'inventory', 'ask', 'approve', 'inspect', 'matrix', 'set-policy', 'export']:
        command = sub.add_parser(name)
        command.add_argument('--run', default='lab01')
        if name not in ['init', 'matrix', 'set-policy', 'export']:
            command.add_argument('--framework', choices=['harness', 'langgraph'], default='harness')
        if name in ['ask', 'inventory', 'baseline']:
            command.add_argument('--case', choices=CASES, default='approved')
        if name in ['ask', 'approve', 'inventory', 'inspect']:
            command.add_argument('--session', default='inventory' if name == 'inventory' else None,
                                 required=name in ['ask', 'approve'])
        if name == 'ask':
            command.add_argument('--question', required=True)
            command.add_argument('--context-mode', choices=['auto', 'off'], default='auto')
            command.add_argument('--skill', action='store_true')
            command.add_argument('--no-approval', action='store_true')
        if name == 'approve':
            command.add_argument('--decision', choices=['approve', 'reject'], required=True)
            command.add_argument('--reviewer', default='lab-operator')
        if name == 'inventory':
            command.add_argument('--offline', action='store_true')
        if name == 'init':
            command.add_argument('--history-rows', type=int, default=240)
        if name == 'set-policy':
            command.add_argument('--days', type=int, required=True)
    args = parser.parse_args()
    safe_name(args.run)
    try:
        if args.command == 'init':
            print(dump(initialize(args.run, args.history_rows)))
        elif args.command == 'baseline':
            store = Store(args.run, args.framework, args.case)
            print(dump({'customer': store.get_customer(store.context['customer_id']),
                        'order': store.get_order(store.context['order_id']),
                        'eligibility': store.eligibility(store.context['order_id']),
                        'refund': store.refund_status(store.context['order_id'])}))
        elif args.command == 'inventory':
            from offline_model import ScriptedModel
            store = Store(args.run, 'harness', args.case)
            agent, trace, folder = build_agent(store, args.session, approval=False,
                                               model=ScriptedModel() if args.offline else None)
            try:
                value = inventory(agent)
                (folder / 'inventory.json').write_text(dump(value), encoding='utf-8')
                print(dump(value))
            finally:
                agent.shutdown()
        elif args.command == 'ask':
            ask(args)
        elif args.command == 'approve':
            approve(args)
        elif args.command == 'inspect':
            inspect_run(args)
        elif args.command == 'matrix':
            value = matrix(args.run)
            (shared_path(args.run) / 'matrix.json').write_text(dump(value), encoding='utf-8')
            print(dump(value))
        elif args.command == 'set-policy':
            print(dump(set_policy(args.run, args.days)))
        elif args.command == 'export':
            destination = ROOT / 'exports'
            destination.mkdir(exist_ok=True)
            path = destination / (args.run + '-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S') + '.zip')
            with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as archive:
                for folder in [shared_path(args.run), Store(args.run, 'harness', 'approved').root, Store(args.run, 'langgraph', 'approved').root]:
                    for item in folder.rglob('*'):
                        if item.is_file():
                            archive.write(item, item.relative_to(ROOT))
            print(path)
    except (ValueError, FileNotFoundError) as exc:
        parser.exit(2, '实验未完成：' + str(exc) + '\n')

if __name__ == '__main__':
    main()
