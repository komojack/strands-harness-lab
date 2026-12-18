"""A scripted, network-free Model ONLY for component verification.

It does not simulate a successful Bedrock answer and is never used by the cloud CLI.
"""
from strands.models.model import Model

class ScriptedModel(Model):
    def __init__(self, turns=None):
        self.turns = list(turns or [])
        self.config = {'model_id': 'offline-scripted', 'context_window_limit': 200000}
        self.requests = []

    def update_config(self, **model_config):
        self.config.update(model_config)

    def get_config(self):
        return self.config

    async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
        import copy
        self.requests.append(copy.deepcopy(messages))
        # Default memory extraction uses a separate, tool-free call. Return an
        # empty valid extraction and leave the main-agent script untouched.
        turn = ({'text': '[]'} if not tool_specs else
                (self.turns.pop(0) if self.turns else {'text': '离线组件验证结束。'}))
        yield {'messageStart': {'role': 'assistant'}}
        if 'tool' in turn:
            tool_use = turn['tool']
            yield {'contentBlockStart': {'contentBlockIndex': 0, 'start': {'toolUse': {
                'toolUseId': tool_use['id'], 'name': tool_use['name']}}}}
            import json
            yield {'contentBlockDelta': {'contentBlockIndex': 0, 'delta': {'toolUse': {
                'input': json.dumps(tool_use.get('input', {}))}}}}
            yield {'contentBlockStop': {'contentBlockIndex': 0}}
            yield {'messageStop': {'stopReason': 'tool_use'}}
        else:
            yield {'contentBlockStart': {'contentBlockIndex': 0, 'start': {}}}
            yield {'contentBlockDelta': {'contentBlockIndex': 0, 'delta': {'text': turn['text']}}}
            yield {'contentBlockStop': {'contentBlockIndex': 0}}
            yield {'messageStop': {'stopReason': 'end_turn'}}
        yield {'metadata': {'usage': {'inputTokens': 0, 'outputTokens': 0, 'totalTokens': 0},
                           'metrics': {'latencyMs': 0}}}

    async def structured_output(self, output_model, prompt, **kwargs):
        raise RuntimeError('离线验证不实现结构化模型输出。')
        yield
