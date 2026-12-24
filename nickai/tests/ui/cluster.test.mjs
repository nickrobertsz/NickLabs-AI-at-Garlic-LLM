// Drive the dashboard against the loopback hub and its active two-stage lease.
import assert from 'node:assert/strict';
import {createRequire} from 'node:module';
const {JSDOM} = createRequire(process.env.JSDOM_FROM)('jsdom');
const base = process.env.HUB_URL;
const dom = await JSDOM.fromURL(base + '/', {
  resources: 'usable', runScripts: 'dangerously',
  beforeParse(w) {
    w.fetch = (url, options) => fetch(new URL(url, base), options);
  }
});
try {
  const w = dom.window;
  await new Promise(resolve => w.addEventListener('load', resolve));
  w.document.querySelector('#tabs a[href="#cluster"]').click();
  const section = w.document.querySelector('[data-view=cluster]');
  for (let i = 0; i < 100 && !section.textContent.includes('waiting-agent'); ++i)
    await new Promise(resolve => setTimeout(resolve, 30));
  assert.equal(section.hidden, false);
  const rows = [...section.querySelectorAll('tbody tr')];
  assert.equal(rows.length, 2);
  for (const [i, row] of rows.entries()) {
    assert.deepEqual([...row.children].map(c => c.textContent),
      ['node-' + i, 'stage', 'test', process.env.ARENA + ' MiB', 'Online', 'Busy']);
  }
  const group = [...section.querySelectorAll('article')].find(g => g.querySelector('h3').textContent === 'test');
  assert.deepEqual([...group.querySelectorAll('.stage-list li')].map(el => el.textContent),
    ['node-0 Ready', 'node-1 Ready / spare Offline']);
  assert.match(group.textContent, /Running · speaker \(node-0 → node-1\)/);
  assert.match(group.textContent, /Waiting · <waiting-agent> ×1/);
  assert.equal(group.querySelector('waiting-agent'), null);
  console.log('Cluster dashboard passed with a busy chain, an offline alternate and a waiting agent.');
} finally {
  dom.window.close();
}
