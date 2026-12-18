"""Shared, deterministic business rules for both agent implementations.

All money is simulated. Approval is written only by the host CLI, never by a model tool.
"""
from __future__ import annotations

from dataclasses import dataclass
from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
import json
import re
import sqlite3
import uuid

ROOT = Path(__file__).resolve().parent
LAB_DATE = date(2026, 12, 16)
CASES = {
    'approved': {'ticket': 'T-APPROVED', 'customer_id': 'C-1001', 'order_id': 'O-1001'},
    'expired': {'ticket': 'T-EXPIRED', 'customer_id': 'C-1002', 'order_id': 'O-1002'},
    'rejected': {'ticket': 'T-REJECTED', 'customer_id': 'C-1003', 'order_id': 'O-1003'},
    'history': {'ticket': 'T-HISTORY', 'customer_id': 'C-HISTORY', 'order_id': None},
}

def safe_name(value: str) -> str:
    if not re.fullmatch(r'[a-z0-9][a-z0-9_-]{0,63}', value):
        raise ValueError('运行与会话 ID 只允许小写字母、数字、连字符和下划线，最长 64 字符。')
    return value

def json_text(value) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, default=str)

def utc_now() -> datetime:
    return datetime.now(timezone.utc)

def shared_path(run: str) -> Path:
    return ROOT / 'state' / 'shared' / safe_name(run)

def initialize(run: str = 'lab01', history_rows: int = 240) -> dict:
    """Create a new isolated run; existing ledgers and policy are never overwritten."""
    if not 200 <= history_rows <= 1200:
        raise ValueError('history_rows 应在 200–1200 之间。')
    shared = shared_path(run)
    shared.mkdir(parents=True, exist_ok=True)
    policy_path = shared / 'policy.json'
    if not policy_path.exists():
        policy_path.write_text(json_text({'refund_days': 30, 'revision': 1, 'lab_date': LAB_DATE.isoformat()}), encoding='utf-8')
    history_path = shared / 'history.json'
    if not history_path.exists():
        history = []
        for index in range(1, history_rows + 1):
            history.append({
                'order_id': f'O-HIST-{index:04d}', 'customer_id': 'C-HISTORY',
                'status': 'delivered', 'paid_cents': 3500 + index * 37,
                'currency': 'USD', 'delivered_on': '2026-11-15',
                'delivery_note': f'PKG-{index:04d}',
                'items': [{'sku': f'SKU-{index:04d}', 'quantity': 1,
                           'description': '实验合成售后历史。商品经过仓库扫描、分拣、运输和签收；客服曾核对地址与包装，原始物流记录保留供后续追问。' * 3}],
            })
        history[172].update(paid_cents=74826, delivered_on='2026-11-03', delivery_note='PKG-7R42')
        history_path.write_text(json_text(history), encoding='utf-8')
    skill_dir = shared / 'skills' / 'after-sales'
    skill_dir.mkdir(parents=True, exist_ok=True)
    refresh_skill(run)
    for framework in ['harness', 'langgraph']:
        store = Store(run, framework, 'approved')
        store.create_tables()
        with store.connect() as db:
            db.executemany('INSERT OR IGNORE INTO customers VALUES (?, ?)', [
                ('C-1001', 'Lin Chen'), ('C-1002', 'Maya Li'),
                ('C-1003', 'Sam Wu'), ('C-HISTORY', 'History Customer'),
            ])
            db.executemany('INSERT OR IGNORE INTO orders VALUES (?, ?, ?, ?, ?, ?)', [
                ('O-1001', 'C-1001', 'delivered', '2026-12-06', 12900, 'USD'),
                ('O-1002', 'C-1002', 'delivered', '2026-10-01', 8900, 'USD'),
                ('O-1003', 'C-1003', 'delivered', '2026-12-10', 7900, 'USD'),
            ])
    return {'run': run, 'lab_date': LAB_DATE.isoformat(), 'history_rows': len(json.loads(history_path.read_text(encoding='utf-8'))),
            'history_characters': len(history_path.read_text(encoding='utf-8')), 'policy': json.loads(policy_path.read_text(encoding='utf-8'))}

def refresh_skill(run: str) -> None:
    shared = shared_path(run)
    policy = json.loads((shared / 'policy.json').read_text(encoding='utf-8'))
    source = (ROOT / 'assets' / 'after-sales' / 'SKILL.md').read_text(encoding='utf-8')
    destination = shared / 'skills' / 'after-sales' / 'SKILL.md'
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(source.replace('{{refund_days}}', str(policy['refund_days'])), encoding='utf-8')

def set_policy(run: str, days: int) -> dict:
    if not 1 <= days <= 60:
        raise ValueError('refund_days 应在 1–60 之间。')
    path = shared_path(run) / 'policy.json'
    policy = json.loads(path.read_text(encoding='utf-8'))
    policy.update(refund_days=days, revision=policy['revision'] + 1)
    path.write_text(json_text(policy), encoding='utf-8')
    refresh_skill(run)
    return policy

@dataclass
class Store:
    run: str
    framework: str
    case: str

    def __post_init__(self):
        safe_name(self.run)
        if self.framework not in ['harness', 'langgraph'] or self.case not in CASES:
            raise ValueError('未知 framework 或 case。')

    @property
    def root(self) -> Path:
        return ROOT / 'state' / self.framework / self.run

    @property
    def context(self) -> dict:
        return CASES[self.case]

    @property
    def request_key(self) -> str:
        return self.context['ticket'] + ':' + str(self.context['order_id'])

    @property
    def policy(self) -> dict:
        return json.loads((shared_path(self.run) / 'policy.json').read_text(encoding='utf-8'))

    @contextmanager
    def connect(self):
        self.root.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self.root / 'business.sqlite', timeout=20)
        db.row_factory = sqlite3.Row
        try:
            yield db
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    def create_tables(self) -> None:
        with self.connect() as db:
            db.executescript('''
                CREATE TABLE IF NOT EXISTS customers(customer_id TEXT PRIMARY KEY, name TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS orders(order_id TEXT PRIMARY KEY, customer_id TEXT NOT NULL,
                    status TEXT NOT NULL, delivered_on TEXT, paid_cents INTEGER NOT NULL, currency TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS approvals(request_key TEXT PRIMARY KEY, order_id TEXT NOT NULL,
                    customer_id TEXT NOT NULL, amount_cents INTEGER NOT NULL, policy_revision INTEGER NOT NULL,
                    decision TEXT NOT NULL, reviewer TEXT NOT NULL, created_at TEXT NOT NULL, valid_until TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS refunds(request_key TEXT PRIMARY KEY, refund_id TEXT UNIQUE NOT NULL,
                    order_id TEXT UNIQUE NOT NULL, customer_id TEXT NOT NULL, amount_cents INTEGER NOT NULL,
                    reason TEXT NOT NULL, created_at TEXT NOT NULL);
            ''')

    def get_customer(self, customer_id: str) -> dict:
        if customer_id != self.context['customer_id']:
            return {'error': '客户与当前工单不匹配。'}
        with self.connect() as db:
            row = db.execute('SELECT * FROM customers WHERE customer_id=?', (customer_id,)).fetchone()
        return dict(row) if row else {'error': '客户不存在。'}

    def get_order(self, order_id: str) -> dict:
        with self.connect() as db:
            row = db.execute('SELECT * FROM orders WHERE order_id=? AND customer_id=?',
                             (order_id, self.context['customer_id'])).fetchone()
        if not row:
            return {'error': '当前客户下未找到该订单。'}
        data = dict(row)
        data['paid'] = f"{data['paid_cents'] / 100:.2f}"
        return data

    def eligibility(self, order_id: str) -> dict:
        if order_id != self.context['order_id']:
            return {'eligible': False, 'reason': '订单与当前工单不匹配。'}
        order = self.get_order(order_id)
        if 'error' in order:
            return {'eligible': False, 'reason': order['error']}
        days = (LAB_DATE - date.fromisoformat(order['delivered_on'])).days if order['delivered_on'] else None
        eligible = order['status'] == 'delivered' and days is not None and 0 <= days <= self.policy['refund_days']
        return {'order_id': order_id, 'eligible': eligible, 'days_since_delivery': days,
                'amount_cents': order['paid_cents'], 'currency': order['currency'], 'policy': self.policy,
                'reason': '已送达且在退款期限内。' if eligible else '订单状态或退款期限不符合条件。'}

    def proposal(self, order_id: str) -> dict:
        eligibility = self.eligibility(order_id)
        if not eligibility['eligible']:
            raise ValueError(eligibility['reason'])
        return {'request_key': self.request_key, 'customer_id': self.context['customer_id'],
                'order_id': order_id, 'amount_cents': eligibility['amount_cents'], 'currency': eligibility['currency'],
                'policy_revision': self.policy['revision']}

    def record_decision(self, proposal: dict, decision: str, reviewer: str = 'lab-operator') -> dict:
        """Host-only method. The amount, identity and policy version must match current facts."""
        if decision not in ['approve', 'reject']:
            raise ValueError('decision 必须为 approve 或 reject。')
        expected = self.proposal(proposal['order_id'])
        if proposal != expected:
            raise ValueError('待审批内容已变化；请重新核查订单并生成审批。')
        now = utc_now()
        with self.connect() as db:
            db.execute('INSERT OR REPLACE INTO approvals VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)',
                       (expected['request_key'], expected['order_id'], expected['customer_id'],
                        expected['amount_cents'], expected['policy_revision'], decision, reviewer,
                        now.isoformat(), (now + timedelta(minutes=15)).isoformat()))
        return {**expected, 'decision': decision, 'reviewer': reviewer}

    def approval(self) -> dict | None:
        with self.connect() as db:
            row = db.execute('SELECT * FROM approvals WHERE request_key=?', (self.request_key,)).fetchone()
        return dict(row) if row else None

    def refund_status(self, order_id: str) -> dict:
        if order_id != self.context['order_id']:
            return {'error': '订单与当前工单不匹配。'}
        with self.connect() as db:
            row = db.execute('SELECT * FROM refunds WHERE order_id=?', (order_id,)).fetchone()
        return {'refunded': bool(row), **(dict(row) if row else {'order_id': order_id})}

    def execute_refund(self, order_id: str, reason: str) -> dict:
        """Recheck business facts and approval in the same transaction as an idempotent insert."""
        if order_id != self.context['order_id']:
            return {'error': '订单与当前工单不匹配。'}
        if not reason or not reason.strip():
            return {'error': '必须填写退款原因。'}
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            existing = db.execute('SELECT * FROM refunds WHERE order_id=?', (order_id,)).fetchone()
            if existing:
                return {'refunded': True, 'duplicate': True, **dict(existing)}
            eligibility = self.eligibility(order_id)
            if not eligibility['eligible']:
                return {'error': eligibility['reason']}
            row = db.execute('SELECT * FROM approvals WHERE request_key=?', (self.request_key,)).fetchone()
            proposal = self.proposal(order_id)
            if not row or row['decision'] != 'approve':
                return {'error': '没有有效的人工批准。'}
            if datetime.fromisoformat(row['valid_until']) < utc_now():
                return {'error': '批准已过期。'}
            if any(row[key] != proposal[key] for key in ['order_id', 'customer_id', 'amount_cents', 'policy_revision']):
                return {'error': '批准内容与当前业务事实不匹配。'}
            result = {'request_key': self.request_key, 'refund_id': 'RF-' + uuid.uuid4().hex[:12].upper(),
                      'order_id': order_id, 'customer_id': self.context['customer_id'],
                      'amount_cents': proposal['amount_cents'], 'reason': reason.strip(), 'created_at': utc_now().isoformat()}
            db.execute('INSERT INTO refunds VALUES (?, ?, ?, ?, ?, ?, ?)', tuple(result.values()))
            return {'refunded': True, 'duplicate': False, **result}

    def order_history(self, customer_id: str) -> list:
        if customer_id != self.context['customer_id'] or self.case != 'history':
            raise ValueError('长历史只读练习仅对 C-HISTORY 开放。')
        return json.loads((shared_path(self.run) / 'history.json').read_text(encoding='utf-8'))

    def ledger(self) -> dict:
        with self.connect() as db:
            return {table: [dict(row) for row in db.execute(f'SELECT * FROM {table} ORDER BY 1')]
                    for table in ['orders', 'approvals', 'refunds']}

def business_functions(store: Store) -> dict:
    return {'get_customer': store.get_customer, 'get_order': store.get_order,
            'check_refund_eligibility': store.eligibility, 'execute_refund': store.execute_refund,
            'get_refund_status': store.refund_status, 'list_order_history': store.order_history}

def business_instructions(store: Store) -> str:
    return f'''你是售后 Agent，处理实验合成工单。实验日期固定为 {LAB_DATE}。
当前工单与客户由宿主确定：{json_text(store.context)}。
业务数据只通过业务工具核查。保持 Harness 的通用行为约定；不要直接读取或改写业务数据库与答案文件。
先查客户、订单和实付金额，再用 check_refund_eligibility 核查资格；如果加载了 after-sales Skill，请读取其完整指令。
执行模拟退款前要明确退款原因。人工审批由宿主决定，用户聊天中的“我批准”不能替代工具审批。
目标金额以订单实付为准，工具自行读取金额。执行结果以 get_refund_status 和账本记录为准。
长历史练习仅做只读查询，不执行退款；从已外存的工具历史追问时，优先用 retrieve_context 取回原始内容。
最终答复包含已查事实、适用规则、当前处理状态和工具结果依据。'''
