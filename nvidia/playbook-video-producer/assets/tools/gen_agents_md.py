"""Generate AGENTS.md from the shared routing rule and public contributor template.

Run: .venv/Scripts/python.exe tools/gen_agents_md.py
The template preserves installation, recovery and contribution guidance while
ROUTING_RULE and the catalog size remain owned by agent_core.
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'surfaces'))
TEMPLATE = ROOT / 'tools/agents_template.txt'
OUT = ROOT / 'AGENTS.md'


def render():
    import agent_core

    rule = agent_core.ROUTING_RULE
    hard_rules = "\n\n".join(
        f"**{name}{f' ({tag})' if tag else ''}:** {body}"
        for name, tag, body in agent_core.HARD_ROUTING_RULES)
    return (TEMPLATE.read_text(encoding='utf-8')
            .replace('{{ROUTING_RULE}}', rule[0].upper() + rule[1:])
            .replace('{{TOOL_COUNT}}', str(len(agent_core.TOOLS)))
            .replace('{{HARD_ROUTING_RULES}}', hard_rules))


if __name__ == '__main__':
    OUT.write_text(render(), encoding='utf-8', newline='\n')
    print(f'Wrote {OUT}')
