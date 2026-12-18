"""Customize a fully assembled Harness; retain its contract and default components."""
from pathlib import Path
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.runtime import ModelSettings, Trace
from strands import tool
from strands.interventions import Confirm, Deny, InterventionHandler, Proceed
from strands_harness import create_harness, HARNESS_CONTRACT
from business import Store, business_instructions, json_text, shared_path

def make_tools(store: Store):
    @tool
    def get_customer(customer_id: str) -> str:
        """查询当前工单客户的资料。"""
        return json_text(store.get_customer(customer_id))

    @tool
    def get_order(order_id: str) -> str:
        """查询当前客户的订单、送达日期与实付；金额以分为单位。"""
        return json_text(store.get_order(order_id))

    @tool
    def check_refund_eligibility(order_id: str) -> str:
        """按实验日期和当前 policy.json 核查该工单的退款资格。"""
        return json_text(store.eligibility(order_id))

    @tool
    def execute_refund(order_id: str, reason: str) -> str:
        """执行模拟退款；工具读取实付、强制验证人工批准并防止重复写入。"""
        return json_text(store.execute_refund(order_id, reason))

    @tool
    def get_refund_status(order_id: str) -> str:
        """读取当前工单的模拟退款账本，核实已写入的编号与金额。"""
        return json_text(store.refund_status(order_id))

    @tool
    def list_order_history(customer_id: str) -> str:
        """返回 C-HISTORY 的完整合成长订单历史，保留原始记录供后续追问。"""
        return json_text(store.order_history(customer_id))

    return [get_customer, get_order, check_refund_eligibility, execute_refund,
            get_refund_status, list_order_history]

class RefundApproval(InterventionHandler):
    """Deterministic approval for the refund operation; no hidden risk-classifier model."""
    name = 'refund-approval'

    def __init__(self, store: Store, pending_path: Path):
        self.store = store
        self.pending_path = pending_path

    def before_tool_call(self, event):
        if event.tool_use['name'] != 'execute_refund':
            return Proceed()
        order_id = event.tool_use.get('input', {}).get('order_id', '')
        if self.store.refund_status(order_id).get('refunded'):
            return Proceed()
        try:
            proposal = self.store.proposal(order_id)
        except ValueError as exc:
            return Deny(reason=str(exc))
        # The host records a decision when it resumes. Confirm consumes the real
        # interrupt response rather than an approval sentence in the user prompt.
        self.pending_path.parent.mkdir(parents=True, exist_ok=True)
        self.pending_path.write_text(json_text({'proposal': proposal, 'tool_use': event.tool_use}), encoding='utf-8')
        return Confirm(prompt='审批这笔模拟退款：\n' + json_text(proposal),
                       evaluate=lambda response: response == 'approve')

def build_agent(store: Store, session_id: str, *, context_mode: str = 'auto',
                use_skill: bool = False, approval: bool = True, model=None):
    model = model or ModelSettings.from_env().strands_model()
    trace_dir = store.root / 'runs' / session_id
    trace = Trace(trace_dir)
    options = {
        'model': model,
        'tools': make_tools(store),
        'instructions': business_instructions(store),
        'session': {'id': session_id, 'dir': str(store.root / 'sessions')},
        'memory': {'dir': str(store.root / 'memory')},
        # A mapping edits the defaults; it retains shell/read/write/edit,
        # programmatic_tool_caller and subagent. It also pins the small-model
        # override used by web_fetch AND default memory extraction.
        'builtin_tools': {'web_fetch': {'model': model}},
        'hooks': [trace],
        'callback_handler': None,
    }
    if use_skill:
        options['skills'] = str(shared_path(store.run) / 'skills')
    if approval:
        options['interventions'] = [RefundApproval(store, trace_dir / 'pending.json')]
    if context_mode == 'off':
        options['context_manager'] = False
    elif context_mode != 'auto':
        raise ValueError('基础实验只支持 auto 或 off。')
    # In auto mode do not override the manager: the factory supplies its normal
    # tuned strategies, retrieval tool and archive. Do not pass a system_prompt.
    agent = create_harness(**options)
    return agent, trace, trace_dir

def inventory(agent) -> dict:
    registry = agent.tool_registry
    session_manager = getattr(agent, 'session_manager', getattr(agent, '_session_manager', None))
    memory_manager = getattr(agent, 'memory_manager', getattr(agent, '_memory_manager', None))
    return {'agent_class': type(agent).__name__,
            'tools': sorted(registry.registry.keys()),
            'context_manager': type(agent.context_manager).__name__ if agent.context_manager else None,
            'session_manager': type(session_manager).__name__ if session_manager else None,
            'memory_manager': type(memory_manager).__name__ if memory_manager else None,
            'session_id': agent.session_id,
            'system_prompt_characters': len(str(agent.system_prompt)),
            'kept_harness_contract': HARNESS_CONTRACT in str(agent.system_prompt)}
