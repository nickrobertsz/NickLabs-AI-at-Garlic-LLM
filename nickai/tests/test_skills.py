"""Skills: the SKILL.md reader, choosing, and what a request looks like when it reaches the console."""
import json
import os
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'hub'))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from nlag_hub import skills  # noqa: E402
from test_hub import HubCase  # noqa: E402


def write(root, name, text, **files):
    d = pathlib.Path(root) / name
    d.mkdir(parents=True)
    (d / 'SKILL.md').write_text(text)
    for k, v in files.items():
        (d / k.replace('__', '.')).write_text(v)
    return d


class Reader(unittest.TestCase):
    def setUp(self):
        self.t = tempfile.TemporaryDirectory()
        self.addCleanup(self.t.cleanup)

    def test_header_forms(self):
        meta, body = skills.parse('---\nname: "a-b"\ndescription: >\n  first line\n  second: line\nallowed-tools:\n  - Read\n  - Bash(git:*)\nmetadata:\n  version: 2.1\n---\n\nDo it.\n---\nmore\n')
        self.assertEqual((meta['name'], meta['description'], meta['version'], meta['allowed-tools'], body), ('a-b', 'first line second: line', '2.1', 'Read, Bash(git:*)', 'Do it.\n---\nmore'))

    def test_broken_skill_does_not_hide_others(self):
        write(self.t.name, 'good', '---\nname: good\ndescription: d\n---\nx')
        write(self.t.name, 'nohead', 'x')
        write(self.t.name, 'badname', '---\nname: ../up\ndescription: d\n---\nx')
        found, bad = skills.discover(where=[pathlib.Path(self.t.name)])
        self.assertEqual((list(found), len(bad)), (['good'], 2))

    def test_first_folder_wins(self):
        a, b = pathlib.Path(self.t.name, 'a'), pathlib.Path(self.t.name, 'b')
        write(a, 's', '---\nname: s\ndescription: mine\n---\nx')
        write(b, 's', '---\nname: s\ndescription: other\n---\nx')
        self.assertEqual(skills.discover(where=[a, b])[0]['s'].description, 'mine')

    def test_files_stay_in_the_folder(self):
        d = write(self.t.name, 's', '---\nname: s\ndescription: d\n---\nx', ref__md='hello')
        pathlib.Path(self.t.name, 'secret').write_text('no')
        os.symlink(pathlib.Path(self.t.name, 'secret'), d / 'link')
        s = skills.Skill(d)
        self.assertEqual((s.files(), s.read('ref.md', 1, 3)), (['ref.md'], 'ell'))
        for bad in ('../secret', 'link', '/etc/hostname', 'none'):
            with self.assertRaises(skills.SkillError):
                s.read(bad)


class Choosing(unittest.TestCase):
    def test_shipped_skills_fit_their_tasks(self):
        found, bad = skills.discover(where=[skills.SHIPPED])
        self.assertEqual(bad, {})
        for task, want in (('This OpenCL kernel crashes on the PlayStation 4 GPU, is the barrier wrong?', 'gcn-compute'),
                           ('Here is the compiler output. Find the first error and its cause.', 'log-analysis'),
                           ('Prepare an assignment for Codex from this report.', 'work-order'),
                           ('Write unit tests for this Python function', 'test-writing')):
            self.assertEqual(skills.choose(found, task), [want], task)
        for task in ('Hello, how are you?', 'What is the capital of Portugal?', 'Write a poem about the sea'):
            self.assertEqual(skills.choose(found, task), [], task)


class Applying(unittest.TestCase):
    def setUp(self):
        self.t = tempfile.TemporaryDirectory()
        self.addCleanup(self.t.cleanup)
        write(self.t.name, 'one', '---\nname: one\ndescription: d\nversion: 3\nallowed-tools: Read, Bash\n---\nRULE ONE')
        write(self.t.name, 'big', '---\nname: big\ndescription: d\n---\n' + 'x' * (skills.MAX_BYTES + 1))
        self.s = skills.discover(where=[pathlib.Path(self.t.name)])[0]

    def test_every_chat_form(self):
        u = [{'role': 'user', 'content': 'hi'}]
        b = {'messages': [{'role': 'system', 'content': [{'type': 'text', 'text': 'base'}]}] + u}
        skills.apply('/v1/chat/completions', b, 'one', self.s)
        self.assertTrue(b['messages'][0]['content'].startswith('base\n\n') and 'RULE ONE' in b['messages'][0]['content'])
        self.assertEqual(b['messages'][1:], u)
        b = {'messages': list(u)}
        skills.apply('/api/chat', b, ['one'], self.s)
        self.assertEqual([m['role'] for m in b['messages']], ['system', 'user'])
        b = {'system': [{'type': 'text', 'text': 'base'}], 'messages': u}
        skills.apply('/v1/messages', b, 'one', self.s)
        self.assertEqual((len(b['system']), b['system'][0]['text']), (2, 'base'))
        b = {'prompt': 'hi', 'system': 'base'}
        skills.apply('/api/generate', b, 'one', self.s)
        self.assertTrue(b['system'].startswith('base') and b['prompt'] == 'hi')

    def test_never_adds_tools_and_reports_missing_ones(self):
        b = {'messages': [{'role': 'user', 'content': 'hi'}], 'tools': [{'name': 'Read'}]}
        active = skills.apply('/v1/messages', b, 'one', self.s)
        self.assertEqual((b['tools'], active[0]['missing_tools'], skills.header(active)), ([{'name': 'Read'}], ['Bash'], 'one@3'))

    def test_refusals(self):
        for path, asked in (('/api/chat', 'none'), ('/api/chat', 'big'), ('/v1/completions', 'one')):
            with self.assertRaises(skills.SkillError):
                skills.apply(path, {'messages': [], 'prompt': 'x'}, asked, self.s)


class ThroughTheHub(HubCase):
    async def test_console_gets_the_text_and_the_answer_names_the_skill(self):
        await self.api('POST', '/hub/v1/consoles/console-1/load', {'model': 'qwen3.5-4b-garlic'})
        await self.settle()
        fake, seen = self.fakes[0], []
        real = fake.chat

        async def spy(request):
            seen.append(await request.json())
            return await real(request)
        for route in fake.app.router.routes():
            if route.resource.canonical == '/v1/chat/completions':
                route._handler = spy
        ask = {'model': 'qwen3.5-4b-garlic', 'stream': True, 'messages': [{'role': 'user', 'content': 'Find the first error in this compiler log'}]}
        for headers, extra, want in (({'X-Skills': 'log-analysis'}, {}, 'log-analysis@1.0.0'), ({'X-Skills': 'auto'}, {}, 'log-analysis@1.0.0'),
                                     ({}, {'skills': ['numeric-check', 'log-analysis']}, 'numeric-check@1.0.0, log-analysis@1.0.0'), ({}, {}, None)):
            async with self.http.post(self.url + '/v1/chat/completions', json={**ask, **extra}, headers=headers) as r:
                await r.read()
                self.assertEqual((r.status, r.headers.get('X-NickLabs-Skills')), (200, want))
        self.assertEqual([m['messages'][0]['role'] for m in seen], ['system', 'system', 'system', 'user'])
        self.assertIn('Find the FIRST error', seen[0]['messages'][0]['content'])
        self.assertTrue(all('skills' not in m and 'tools' not in m for m in seen))
        d = await self.api('POST', '/v1/chat/completions', {**ask, 'skills': 'no-such'}, status=400)
        self.assertIn('unknown skill', d['error']['message'])
        listed = await self.api('GET', '/hub/v1/skills', status=200)
        self.assertIn('log-analysis', [s['name'] for s in listed['skills']])
        one = await self.api('GET', '/hub/v1/skills/log-analysis', status=200)
        self.assertTrue(one['instructions'].startswith('1. Find the FIRST'))


if __name__ == '__main__':
    unittest.main()
