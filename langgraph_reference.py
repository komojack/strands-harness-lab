"""Same business functions and model, with explicit graph, approval and checkpoint wiring."""
from __future__ import annotations

from pathlib import Path
from typing import Annotated, TypedDict
import json
import re
import sys
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.runtime import ModelSettings, Trace, dump
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage, BaseMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import interrupt
from business import Store, business_functions, business_instructions, shared_path
from agent_factory import make_tools

class GraphState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

def tool_definitions(store: Store) -> list:
    definitions = []
    for tool in make_tools(store):
        spec = tool.tool_spec
        definitions.append({'type': 'function', 'function': {
            'name': spec['name'], 'description': spec['description'],
            'parameters': spec['inputSchema']['json']}})
    definitions.append({'type': 'function', 'function': {
        'name': 'read_history_artifact', 'description': '读取参考项目自己外存的完整工具结果；artifact_id 来自先前工具结果。',
        'parameters': {'type': 'object', 'properties': {'artifact_id': {'type': 'string'}},
                       'required': ['artifact_id']}}})
    return definitions

def build_graph(store: Store, checkpointer, trace: Trace, *, use_skill=False, model=None):
    base_model = model or ModelSettings.from_env().langchain_model()
    tool_model = base_model.bind_tools(tool_definitions(store))
    functions = business_functions(store)
    artifacts = store.root / 'artifacts'
    artifacts.mkdir(parents=True, exist_ok=True)
    instructions = business_instructions(store)
    if use_skill:
        # Same domain instruction source; the reference attaches it explicitly.
        instructions += '\n' + (shared_path(store.run) / 'skills/after-sales/SKILL.md').read_text(encoding='utf-8')

    def read_history_artifact(artifact_id: str):
        if not re.fullmatch(r'history-[a-f0-9]{32}', artifact_id):
            raise ValueError('artifact_id 必须来自工具结果。')
        return json.loads((artifacts / (artifact_id + '.json')).read_text(encoding='utf-8'))

    functions['read_history_artifact'] = read_history_artifact

    def model_node(state: GraphState):
        messages = state['messages']
        model_input = messages
        # Complete turns are summarized for the model input; original history
        # remains in the persistent checkpoint. Use the same configured model.
        if len(messages) > 10 and sum(len(str(message.content)) for message in messages) > 24000:
            split = len(messages) - 6
            while split > 1 and not isinstance(messages[split], HumanMessage):
                split -= 1
            if split > 1:
                old = '\n'.join(f'{message.type}: {message.content}' for message in messages[:split])
                summary = base_model.invoke([SystemMessage(content='压缩售后历史，保留工单、订单、金额、规则、批准状态和外存 artifact_id。'),
                                             HumanMessage(content=old)])
                trace.write('summary_model', usage=getattr(summary, 'usage_metadata', {}), answer=summary.content)
                model_input = [SystemMessage(content='此前会话摘要：' + str(summary.content)), *messages[split:]]
        response = tool_model.invoke([SystemMessage(content=instructions), *model_input])
        trace.write('main_model', usage=getattr(response, 'usage_metadata', {}),
                    response=response.model_dump(mode='json'))
        return {'messages': [response]}

    def tools_node(state: GraphState):
        response = state['messages'][-1]
        results = []
        for call in response.tool_calls:
            name, arguments = call['name'], call['args']
            trace.write('before_tool', tool_use={'name': name, 'input': arguments, 'toolUseId': call['id']})
            try:
                if name == 'execute_refund' and not store.refund_status(arguments.get('order_id', '')).get('refunded'):
                    proposal = store.proposal(arguments.get('order_id', ''))
                    decision = interrupt({'proposal': proposal, 'tool_use': call})
                    if decision != 'approve':
                        value = {'error': '人工拒绝模拟退款。'}
                    else:
                        value = functions[name](**arguments)
                else:
                    value = functions[name](**arguments)
            except (ValueError, KeyError, FileNotFoundError) as exc:
                value = {'error': str(exc)}
            raw = dump(value)
            trace.write('after_tool', tool_use={'name': name, 'input': arguments, 'toolUseId': call['id']},
                        result={'content': [{'text': raw}]})
            if name != 'read_history_artifact' and len(raw) > 6000:
                artifact_id = 'history-' + uuid.uuid4().hex
                (artifacts / (artifact_id + '.json')).write_text(raw, encoding='utf-8')
                raw = dump({'preview': raw[:3000], 'artifact_id': artifact_id,
                            'instruction': '完整内容已外存；后续需要事实时使用 read_history_artifact。'})
            results.append(ToolMessage(content=raw, tool_call_id=call['id'], name=name))
        return {'messages': results}

    def route(state: GraphState):
        return 'tools' if getattr(state['messages'][-1], 'tool_calls', None) else END

    builder = StateGraph(GraphState)
    builder.add_node('agent', model_node)
    builder.add_node('tools', tools_node)
    builder.add_edge(START, 'agent')
    builder.add_conditional_edges('agent', route, {'tools': 'tools', END: END})
    builder.add_edge('tools', 'agent')
    return builder.compile(checkpointer=checkpointer)
