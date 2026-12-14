// Unit tests for the components in app.js, with Node's built-in test runner (no dependencies).
// Run: node --test app.test.mjs
//
// app.js is a browser script without exports, so it is loaded into a vm context that stands in for
// the page: the real vendored React, plus stubs for the few browser globals app.js touches.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';

const read = name => readFileSync(new URL(name, import.meta.url), 'utf8');
const state = [];   // every value a component passes to a useState setter
const browser = { location: { port: '' }, document: { getElementById: () => null },
  ReactDOM: { createRoot: () => ({ render() {} }) } };
browser.window = browser.self = browser;   // in a browser the global object is also `window` and `self`
const context = vm.createContext(browser);
vm.runInContext(read('vendor/react.production.min.js'), context);
// ponytail: hooks need React's renderer, so useState is a plain stand-in and each component is called
// as a function. This checks what a component shows for given props. The polling in App is covered
// only by the browser tests (tests/e2e); use a DOM test library if component state needs unit tests.
context.React.useState = initial => [initial, value => state.push(value)];
context.React.useRef = initial => ({ current: initial });
context.React.useEffect = () => {};
vm.runInContext(read('app.js'), context);
const { JobCard, JobList, JobPlan, MatchesPage, PlanPanel, PreferencesStep, ResumePanel, ResumeStep } = context;

/** Every HTML element under a node, with function components called. */
function elements(node, found = []) {
  if (Array.isArray(node)) node.forEach(child => elements(child, found));
  else if (node && typeof node === 'object') {
    if (typeof node.type === 'function') elements(node.type(node.props), found);
    else {
      if (typeof node.type === 'string') found.push(node);
      elements(node.props.children, found);
    }
  }
  return found;
}

/** The text a node shows. */
function text(node) {
  if (node == null || typeof node === 'boolean') return '';
  if (Array.isArray(node)) return node.map(text).join('');
  if (typeof node !== 'object') return String(node);
  return typeof node.type === 'function' ? text(node.type(node.props)) : text(node.props.children);
}

const find = (node, wanted) => elements(node).find(wanted);
const button = (node, label) => find(node, el => el.type === 'button' && text(el) === label);

const job = { job_id: 'j1', title: 'Data Scientist', company: 'Acme', location: 'Boston, MA',
  url: 'https://example.com/j1', action: 'reframe', eligibility: 'not_met', required_coverage: 0.625,
  notes: [], more_notes: 0, related_skills: null };
const where = (company, priority = 'required') => ({ job_id: company, company, title: 'Data Scientist', priority });
const plan = { within_reach: 3, show_on_resume: [], more_show_on_resume: 0, more_to_build: 4,
  to_build: [{ label: 'spark', kind: 'skill', required_in: 2, jobs: [where('Acme'), where('Beta')] },
    { label: 'dbt', kind: 'skill', required_in: 0, jobs: [where('Acme', 'preferred'), where('Gamma', 'preferred')] }] };
const resume = {
  lines: [{ id: 'E1.1', text: 'Built dashboards in Tableau.' }, { id: 'E1.2', text: 'Wrote Spark pipelines.' },
    { id: 'P1.1', text: 'Co-authored a poster.' }],
  jobs: [{ job_id: 'j1', company: 'Acme', title: 'Data Scientist' }, { job_id: 'j2', company: 'Beta', title: 'Analyst' },
    { job_id: 'j3', company: 'Gamma', title: 'Engineer' }],
  cites: [{ job_id: 'j1', quote: 'Experience with Spark', priority: 'required', lines: ['E1.2'] },
    { job_id: 'j2', quote: 'Build data pipelines', priority: 'preferred', lines: ['E1.1', 'E1.2'] },
    { job_id: 'j2', quote: 'Big data tools', priority: 'required', lines: ['E1.2'] }] };
const matches = props => MatchesPage({ onBack() {}, onFresh() {}, reused: false, run: null, result: null,
  error: '', offline: false, ...props });
const resumeStep = props => ResumeStep({ resume: null, onChange() {}, onNext() {}, offline: false, ...props });

test('job card shows the action, eligibility, coverage and posting link', () => {
  const card = JobCard({ job });
  assert.equal(text(find(card, el => el.props.className === 'badge badge-reframe')), 'Reframe');
  assert.match(text(card), /Acme · Boston, MA/);
  assert.match(text(card), /Eligibility: not met · Required coverage: 63%/);
  assert.equal(find(card, el => el.type === 'a').props.href, 'https://example.com/j1');
});

test('job card says when coverage cannot be assessed, and marks unchecked candidates', () => {
  assert.match(text(JobCard({ job: { ...job, required_coverage: null } })), /Required coverage: Unable to assess/);
  const candidate = JobCard({ job: { ...job, action: 'preliminary' } });
  assert.equal(text(find(candidate, el => el.props.className === 'badge badge-preliminary')), 'Candidate');
  assert.match(text(candidate), /still being checked/);
  assert.doesNotMatch(text(candidate), /Required coverage/);
});

test('job card labels notes by type and shows warnings and related skills only when present', () => {
  const notes = ['build', 'reframe', 'review', 'build'].map((type, i) => ({ type, text: `note ${i}` }));
  const full = text(JobCard({ job: { ...job, notes, more_notes: 2, level_basis: 'unspecified',
    quality_warning: 'Listed location: Paris.',
    related_skills: { listed: ['python', 'sql'], often_also: [{ skill: 'spark', probability: 0.424 }] } } }));
  assert.match(full, /Why this recommendation · 1 to check · 1 to show more · 2 missing/);
  assert.match(full, /Missing: note 0.*Show more: note 1.*Check: note 2.*Missing: note 3.*2 additional notes are omitted/);
  assert.match(full, /Listed location: Paris\./);
  assert.match(full, /Experience level not confirmed/);
  assert.match(full, /Postings that list python, sql often also list: spark 42%/);
  for (const absent of [/Why this recommendation/, /Related skills/, /Experience level not confirmed/]) {
    assert.doesNotMatch(text(JobCard({ job })), absent);
  }
});

test('related skills show suggestions without model validation statistics', () => {
  const result = { phase: 'complete', skill_model: { postings: 232, recall_at_3: 0.37, baseline_recall_at_3: 0.34 },
    jobs: [{ ...job, related_skills: { listed: ['sql'], often_also: [{ skill: 'spark', probability: 0.4 }] } }] };
  const list = text(JobList({ result }));
  assert.match(list, /Postings that list sql often also list: spark 40%/);
  assert.doesNotMatch(list, /Model check|unique postings|top 3 guesses|baseline|37%|34%/);
});

test('job card keeps its notes and related skills closed until the user opens them', () => {
  const card = JobCard({ job: { ...job, notes: [{ type: 'build', text: 'note' }],
    related_skills: { listed: ['sql'], often_also: [{ skill: 'spark', probability: 0.4 }] } } });
  const folds = elements(card).filter(el => el.type === 'details');
  assert.deepEqual(folds.map(el => text(find(el, child => child.type === 'summary'))),
    ['Why this recommendation · 1 missing', 'Related skills (experimental)']);
  assert.ok(folds.every(el => !el.props.open));
});

test('filters count only cards on screen, after matching is complete', () => {
  const result = { phase:'complete', total_matched:12, jobs:[job, { ...job, job_id:'j2', action:'build' }] };
  const list = JobList({ result });
  assert.equal(button(list, 'Apply 0').props.disabled, true);
  assert.equal(button(list, 'All 2').props['aria-pressed'], true);
  button(list, 'Build 1').props.onClick();
  assert.equal(state.at(-1), 'build');
  assert.equal(button(JobList({ result:{ ...result, phase:'partial' } }), 'Build 1'), undefined);
});

test('plan distinguishes requirements, preferences and duties for the same skill', () => {
  const mixed = { label:'SQL', required_in:1, jobs:[where('A'), where('B', 'preferred'), where('C', 'duty')] };
  const panel = PlanPanel({ plan:{ ...plan, to_build:[mixed] }, topics:['SQL'], onPractice:label => state.push(label) });
  assert.match(text(panel), /SQL · required in 1, nice to have in 1, responsibility in 1/);
  assert.match(text(panel), /C – Data Scientist \(responsibility\)/);
  assert.equal(elements(panel).filter(el => el.props.type === 'checkbox').length, 1);
  button(panel, 'Practice →').props.onClick();
  assert.equal(state.at(-1), 'SQL');
});

test('practice links and options use only API topics, even if a saved plan includes pay details', () => {
  const labels = ['$35/Hr USD', 'California Hourly Rate:', 'Expected Compensation:',
    'The anticipated hourly rate for this position is listed below.', 'Build dashboards'];
  const to_build = labels.map(label => ({ label, kind:'capability', required_in:0, jobs:[where('Acme', 'preferred')] }));
  const result = { phase:'complete', jobs:[job], plan:{ ...plan, to_build, show_on_resume:[plan.to_build[0]] },
    practice_skills:['spark'] };
  const page = elements(matches({ result }));
  assert.deepEqual(page.filter(el => el.type === 'option').map(text), result.practice_skills);
  assert.deepEqual(page.filter(el => el.type === 'button' && text(el) === 'Practice →')
    .map(el => el.props['aria-label']), ['Practice spark']);
  const older = matches({ result:{ ...result, practice_skills:undefined } });
  assert.doesNotMatch(text(older), /Learn & practice|Practice →/);
});

test('plan panel counts each item over the jobs within reach', () => {
  const panel = text(PlanPanel({ plan, offline: false }));
  assert.match(panel, /Based on your 3 jobs within reach\./);
  assert.match(panel, /spark · required in 2 of 3 jobs within reach/);
  assert.match(panel, /Which jobsAcme – Data ScientistBeta – Data Scientist/);   // job names sit in a closed <details>
  assert.match(panel, /dbt · nice to have in 2 of 3 jobs within reach/);
  assert.match(panel, /Acme – Data Scientist \(nice to have\)/);
  assert.doesNotMatch(panel, /Skills to name explicitly|Nothing to add/);
  assert.match(panel, /4 more not shown\./);
  assert.match(text(PlanPanel({ plan: { ...plan, within_reach: 1 }, offline: false })),
    /Based on your 1 job within reach\./);
});

test('plan panel says which jobs would change action, only where the API says so', () => {
  const moved = (company, action, if_closed) => ({ ...where(company), action, if_closed });
  const changing = { ...plan, to_build: [{ label: 'spark', kind: 'skill', required_in: 3,
    jobs: [moved('Acme', 'build', 'apply'), moved('Beta', 'build', 'reframe'), moved('Delta', 'build', 'apply'),
      where('Gamma')] }, plan.to_build[1]] };
  const panel = text(PlanPanel({ plan: changing, offline: false }));
  assert.match(panel, /If your resume fully showed this: 2 jobs would move to Apply, 1 job to Reframe\./);
  assert.match(panel, /Acme – Data Scientist · Build → Apply/);
  assert.match(panel, /Beta – Data Scientist · Build → Reframe/);
  assert.match(panel, /Gamma – Data Scientist(?! ·)/);   // no change known: nothing is claimed
  assert.equal(panel.match(/If your resume fully showed this/g).length, 1);   // the dbt item has no such line
  assert.match(panel, /How is “would move” worked out\?.*not a prediction of a hiring decision/);
  assert.doesNotMatch(text(PlanPanel({ plan, offline: false })), /would move/);
});

test('plan panel explains an empty plan, and why in offline mode', () => {
  const empty = { ...plan, within_reach: 0, to_build: [] };
  const online = text(PlanPanel({ plan: empty, offline: false }));
  assert.match(online, /No job is within reach yet/);
  assert.doesNotMatch(online, /offline run/);
  assert.doesNotMatch(online, /Learn or get experience/);
  assert.match(text(PlanPanel({ plan: empty, offline: true })), /This is an offline run/);
});

test('job plan links real gaps to their notes and emphasizes the next action', () => {
  const card = { ...job, eligibility:'met', practice_skills:['SQL'], notes:[{ type:'build', text:'Demonstrate joins.', cites:['R4'] }],
    plan:{ to_build:[{ label:'SQL', kind:'skill', requirement_ids:['R4'] }] } };
  const view = action => JobPlan({ job:{ ...card, action }, checks:{ values:{} }, onResume() {}, onInterview() {},
    onPractice:skill => state.push(skill) });
  const next = action => text(find(view(action), el => el.props.className === 'plan-link'));
  assert.equal(next('apply'), 'Mock interview →');
  assert.equal(next('reframe'), 'Review resume →');
  assert.equal(next('build'), 'Practice a skill →');
  assert.equal(elements(view('build')).filter(el => el.props.type === 'checkbox').length, 1);
  button(view('build'), 'Practice SQL →').props.onClick();
  assert.equal(state.at(-1), 'SQL');
});

test('a named reframe beyond the card preview also appears on the focused resume', () => {
  const selected = { ...job, plan:{ show_on_resume:[{ label:'SQL', jobs:[
    { job_id:'other', priority:'preferred' }, { job_id:job.job_id, priority:'required' }] }] } };
  for (const panel of [JobPlan({ job:selected }), ResumePanel({ resume, selected })]) {
    assert.match(text(panel), /Name “SQL” in a bullet/);
    assert.doesNotMatch(text(panel), /nice to have/);
  }
});

test('plan and resume keep the action visible and put full evidence under Details', () => {
  const quote = 'Ability to write clearly to explain analytical findings to stakeholders, team members, and partners';
  const note = { type:'reframe', quotes:[quote], cites:['R13','E1.1'],
    text:'Ability to write clearly… (nice to have) — partly shown in E1.1 "Built dashboards…": Explain who used the report.' };
  const selected = { ...job, notes:[note] };
  for (const panel of [JobPlan({ job:selected, lines:resume.lines }), ResumePanel({ resume, selected })]) {
    const item = find(panel, el => el.props.className === 'advice expandable');
    const title = text(find(item, el => el.props.className === 'task'));
    assert.equal(title, 'Show how you explain analytical findings to stakeholders in writing.');
    const details = find(item, el => el.type === 'details');
    assert.equal(details.props.open, undefined);
    assert.ok(text(details).includes(quote));
    assert.ok(text(details).includes(resume.lines[0].text));
    assert.match(text(details), /Explain who used the report/);
    assert.doesNotMatch(text(details), /E1\.1|Built dashboards…/);
  }
});

test('long requirements become short checks and actions, including older notes', () => {
  const title = (type, text, skills) => context.taskTitle({ type, text, skills });
  assert.equal(title('review', 'Please confirm — "Currently pursuing a degree in computer science, economics or finance"'),
    'Check your degree and field of study.');
  assert.equal(title('review', 'Soft skill, show it in your cover letter or interview: Interest in payments'),
    'Explain your interest in payments.');
  assert.equal(title('build', 'Comfort with developer tools and data visualization — not shown: no examples',
    ['Git', 'visualization']), 'Practice Git and data visualization.');
  assert.match(title('build', 'Bonus points: Experience in marketplace design, transportation, ridesharing and algorithms'),
    /marketplace design/);
});

test('53 jobs still need only one meter for each resume bullet', () => {
  const jobs = Array.from({ length:53 }, (_, i) => ({ ...job, job_id:String(i) }));
  const cites = jobs.slice(0, 32).map(j => ({ job_id:j.job_id, lines:['E1.1'], quote:'Use Tableau' }));
  const panel = ResumePanel({ resume:{ jobs, cites, lines:[resume.lines[0]] } });
  assert.match(text(panel), /Cited in 32 of 53 jobs/);
  assert.equal(elements(panel).filter(el => el.props.className === 'meter').length, 1);
});

test('the full plan and resume use evidence beyond the card preview without duplicating it', () => {
  const detail = 'Show the scale of your work with data.';
  const selected = { ...job, notes:[{ type:'review', text:'Please confirm — "Check the deadline".',
    quotes:['Check the deadline.'] }], additional_notes:[{ type:'reframe', text:detail, cites:['R4','E1.2'],
    quotes:['Ability to translate ambiguous product questions into clear, useful charts.'] }], more_notes:1 };
  const card = text(JobCard({ job:selected, onSelect() {} }));
  assert.doesNotMatch(card, /Please confirm|charts/);
  assert.match(card, /See all steps in Plan/);
  for (const panel of [JobPlan({ job:selected, lines:resume.lines }), ResumePanel({ resume, selected })]) {
    assert.match(text(panel), /clear, useful charts/);
    assert.match(text(panel), /Wrote Spark pipelines/);
    assert.doesNotMatch(text(panel), /omitted|Please confirm/);
  }
});

test('alternative skills have individual practice links and the posting still says or', () => {
  const item = { label:'Pandas or scikit-learn', practice_topics:['Pandas','scikit-learn'], requirement_ids:['R1'] };
  const selected = { ...job, notes:[{ type:'build', cites:['R1'], text:'Use a library.' }],
    practice_skills:item.practice_topics, plan:{ to_build:[item] } };
  const panel = JobPlan({ job:selected, onPractice:skill => state.push(skill) });
  assert.match(text(panel), /Practice Pandas or scikit-learn/);
  for (const skill of item.practice_topics) {
    button(panel, 'Practice ' + skill + ' →').props.onClick();
    assert.equal(state.at(-1), skill);
  }
});

test('a mixed requirement keeps the resume edit separate from the skill to practice', () => {
  const quote = 'Support the design and optimization of data pipelines.';
  const note = { type:'build', cites:['R13','E1.2','R14','R16'], quotes:[quote],
    text:'Data pipelines — If accurate, use the word "Data Pipelines" in that bullet; optimization is not shown.' };
  const edit = { label:'Data Pipelines', requirement_ids:['R13'] };
  const gap = { label:'optimization', requirement_ids:['R14', 'R16'] };
  // In older reports a separate clause on the same sentence also named the pipeline as missing.
  for (const to_build of [[gap], [{ ...edit, requirement_ids:['R16'] }, gap]]) {
    const selected = { ...job, action:'build', eligibility:'met', notes:[note], practice_skills:['Data Pipelines', 'optimization'],
      plan:{ show_on_resume:[edit], to_build } };
    const panel = JobPlan({ job:selected, checks:{ values:{} }, lines:resume.lines, onPractice:skill => state.push(skill) });
    for (const view of [panel, JobCard({ job:selected, lines:resume.lines })]) {
      assert.match(text(view), /Practice optimization\./);
      assert.doesNotMatch(text(view), /Practice Data Pipelines/);
      assert.ok(text(view).includes(quote));
    }
    for (const view of [panel, ResumePanel({ resume, selected })]) {
      assert.match(text(view), /Name “Data Pipelines” in a bullet/);
      assert.match(text(view), /Wrote Spark pipelines/);
    }
    for (const action of ['Practice a skill →', 'Practice optimization →']) {
      button(panel, action).props.onClick();
      assert.equal(state.at(-1), 'optimization');
    }
  }
});

test('matches page names the running stage until a result arrives, or shows the error', () => {
  assert.match(text(matches({ run: { stage: 'matching' } })), /Checking job requirements/);
  assert.match(text(matches({})), /Starting your match/);
  const failed = matches({ error: 'Matching could not be completed.' });
  assert.equal(text(find(failed, el => el.props.role === 'alert')), 'Matching could not be completed.');
  assert.equal(find(failed, el => el.props.role === 'status'), undefined);
});

test('matches page shows the plan only for a complete result that has jobs', () => {
  const result = { phase: 'complete', total_matched: 5, candidate_count: 9, showing: 1, jobs: [job], plan };
  const done = text(matches({ result }));
  assert.match(done, /5 jobs checked · Showing 1/);
  assert.match(done, /Your next steps/);   // in the page, but on the hidden Plan tab (next test)
  const partial = text(matches({ result: { ...result, phase: 'partial' } }));
  assert.match(partial, /5 of 9 jobs checked · Showing 1\. Recommendations may change/);
  assert.doesNotMatch(partial, /Your next steps|Learn & practice/);
  const early = text(matches({ result: { ...result, phase: 'preliminary', jobs: [{ ...job, action: 'preliminary' }] } }));
  assert.match(early, /9 candidates found · Showing 1/);
  assert.doesNotMatch(early, /Your next steps|Learn & practice/);
  const none = text(matches({ result: { ...result, jobs: [], showing: 0 } }));
  assert.match(none, /No jobs match these role and experience selections\./);
  assert.doesNotMatch(none, /Your next steps|Learn & practice/);
  assert.doesNotMatch(text(matches({ result: { ...result, plan: null } })), /Your next steps/);   // older saved results
});

test('jobs and plan are separate tabs, and the plan tab waits for a complete result', () => {
  const result = { phase: 'complete', total_matched: 5, candidate_count: 9, showing: 1, jobs: [job], plan,
    practice_skills: ['spark', 'dbt'] };
  const tabs = page => elements(page).filter(el => el.props.role === 'tab');
  const panels = page => elements(page).filter(el => el.props.role === 'tabpanel');
  const done = matches({ result });
  assert.deepEqual(tabs(done).map(text), ['Jobs', 'Plan', 'Learn & practice']);
  assert.deepEqual(tabs(done).map(el => el.props['aria-selected']), [true, false, false]);
  // The page opens on the jobs; the plan panel is in the page but hidden.
  assert.deepEqual(panels(done).map(el => [el.props.hidden, /Your next steps/.test(text(el))]),
    [[true, true], [true, false], [false, false]]);
  tabs(done)[1].props.onClick();
  assert.equal(state.at(-1), 'plan');
  const partial = matches({ result: { ...result, phase: 'partial' } });
  assert.equal(tabs(partial)[1].props.disabled, true);
  assert.equal(text(tabs(partial)[1]), 'Plan (after all jobs are checked)');
  assert.equal(panels(partial).length, 1);
  // No tab bar when a plan can never come: no jobs, or an older saved result without a plan.
  assert.equal(tabs(matches({ result: { ...result, jobs: [], showing: 0 } })).length, 0);
  assert.equal(tabs(matches({ result: { ...result, plan: null } })).length, 0);
});

test('resume panel puts the most-cited line first and uses a single meter per line', () => {
  const panel = ResumePanel({ resume, offline: false });
  const lines = find(panel, el => el.props.className === 'lines').props.children;
  assert.deepEqual(lines.map(line => line.key), ['E1.2', 'E1.1', 'P1.1']);
  assert.match(text(lines[0]), /Wrote Spark pipelines\.Cited in 2 of 3 jobs/);
  assert.match(text(lines[1]), /Cited in 1 of 3 jobs/);
  assert.match(text(lines[2]), /Co-authored a poster\.Not cited in these 3 jobs/);
  const meter = line => find(line, el => el.props.className === 'meter').props.children;
  assert.equal(meter(lines[0]).props.style.width, `${200 / 3}%`);
  assert.equal(meter(lines[1]).props.style.width, `${100 / 3}%`);
  assert.equal(meter(lines[2]).props.style.width, '0%');
  // The requirements stay closed; a requirement names the other lines the judge cited with this one.
  const details = find(lines[1], el => el.type === 'details');
  assert.equal(details.props.open, undefined);
  assert.equal(text(find(details, el => el.type === 'summary')), 'Which requirement');
  assert.match(text(details),
    /Beta – Analyst: “Build data pipelines” \(nice to have\) · cited together with: “Wrote Spark pipelines\.”/);
  const cited = find(find(lines[0], el => el.type === 'details'), el => el.type === 'ul').props.children.map(text);
  assert.deepEqual(cited, ['Acme – Data Scientist: “Experience with Spark”',   // one line cited: nothing to add
    'Beta – Analyst: “Build data pipelines” (nice to have) · cited together with: “Built dashboards in Tableau.”',
    'Beta – Analyst: “Big data tools”']);
  assert.equal(find(lines[2], el => el.type === 'details'), undefined);
});

test('resume panel explains an empty result, and why in offline mode', () => {
  const none = { ...resume, cites: [] };
  assert.match(text(ResumePanel({ resume: none, offline: false })), /cited none of your resume lines for these jobs\.$/);
  assert.match(text(ResumePanel({ resume: none, offline: true })), /offline run: the AI judge was not called/);
  assert.equal(find(ResumePanel({ resume: none, offline: true }), el => el.props.className === 'lines'), undefined);
});

test('a complete result with resume lines adds the resume tab and names the most-cited line', () => {
  const result = { phase: 'complete', total_matched: 3, showing: 1, jobs: [job], plan, resume,
    practice_skills: ['spark', 'dbt'] };
  const tabs = page => elements(page).filter(el => el.props.role === 'tab');
  const headline = page => find(page, el => el.props.className === 'headline');
  const done = matches({ result });
  assert.deepEqual(tabs(done).map(text), ['Jobs', 'Plan', 'Learn & practice', 'Your resume']);
  assert.match(text(headline(done)),
    /^Your most-cited resume line: “Wrote Spark pipelines\.” The matcher cites it in 2 of 3 jobs checked\. See every line$/);
  button(done, 'See every line').props.onClick();
  assert.equal(state.at(-1), 'resume');
  const panels = elements(done).filter(el => el.props.role === 'tabpanel');
  assert.deepEqual(panels.map(el => el.props.hidden), [true, true, true, false]);
  // Nothing to name when no line is cited; no tab for a partial result or a result saved without resume lines.
  const empty = matches({ result: { ...result, resume: { ...resume, cites: [] } } });
  assert.equal(headline(empty), undefined);
  assert.equal(tabs(empty).length, 4);
  for (const other of [{ ...result, phase: 'partial', candidate_count: 9 }, { ...result, resume: null }]) {
    assert.equal(headline(matches({ result: other })), undefined);
    assert.equal(tabs(matches({ result: other })).length, other.phase === 'partial' ? 2 : 3);
  }
});

test('a level note that applies to every card is shown once, above the cards', () => {
  const unsure = id => ({ ...job, job_id: id, level_basis: 'unspecified' });
  const result = { phase: 'complete', total_matched: 2, showing: 2, jobs: [unsure('j1'), unsure('j2')], plan: null };
  const all = text(matches({ result }));
  assert.equal(all.match(/Experience level is not confirmed from any of these postings/g).length, 1);
  assert.doesNotMatch(all, /Experience level not confirmed from the posting;/);
  const some = text(matches({ result: { ...result, jobs: [unsure('j1'), { ...job, job_id: 'j2' }] } }));
  assert.equal(some.match(/Experience level not confirmed from the posting;/g).length, 1);   // on its own card
  assert.doesNotMatch(some, /any of these postings/);
});

test('a saved result offers a fresh run', () => {
  let fresh = 0;
  const result = { phase: 'complete', total_matched: 1, showing: 1, jobs: [job], plan: null };
  const saved = matches({ result, reused: true, onFresh: () => { fresh += 1; } });
  assert.match(text(saved), /Showing a saved result/);
  button(saved, 'Run fresh matching').props.onClick();
  assert.equal(fresh, 1);
  assert.doesNotMatch(text(matches({ result })), /Showing a saved result/);
});

test('view matches needs at least one role and one level', () => {
  const view = preferences => button(
    PreferencesStep({ preferences, onChange() {}, onBack() {}, onMatch() {} }), 'View matches');
  assert.equal(view({ roles: [], levels: [] }).props.disabled, true);
  assert.equal(view({ roles: ['DS'], levels: [] }).props.disabled, true);
  assert.equal(view({ roles: [], levels: ['new_grad'] }).props.disabled, true);
  assert.equal(view({ roles: ['DS'], levels: ['new_grad'] }).props.disabled, false);
});

test('a role checkbox adds the role, and removes it when clicked again', () => {
  const changes = [];
  const boxes = preferences => elements(PreferencesStep({ preferences, onChange: value => changes.push(value),
    onBack() {}, onMatch() {} })).filter(el => el.type === 'input');
  boxes({ roles: [], levels: [] })[1].props.onChange();       // the second role is Data Scientist
  boxes({ roles: ['DS'], levels: [] })[1].props.onChange();
  // Compared as JSON: the values come from the vm context, so they are not deep-equal to arrays made here.
  assert.equal(JSON.stringify(changes), JSON.stringify([{ roles: ['DS'], levels: [] }, { roles: [], levels: [] }]));
});

test('resume step accepts PDF and DOCX up to 10 MB and refuses other files', () => {
  const chosen = [];
  const input = find(resumeStep({ onChange: file => chosen.push(file.name) }), el => el.type === 'input');
  const pick = (name, size) => {
    const target = { files: [{ name, size }], value: name };
    input.props.onChange({ target });
    return target.value;   // the component clears the input when it refuses a file
  };
  assert.equal(pick('cv.PDF', 10 * 1024 * 1024), 'cv.PDF');   // exactly 10 MB is allowed
  assert.equal(pick('cv.docx', 1), 'cv.docx');
  for (const [name, size] of [['cv.txt', 100], ['cv.pdf', 0], ['cv.pdf', 10 * 1024 * 1024 + 1]]) {
    assert.equal(pick(name, size), '');
    assert.equal(state.at(-1), 'Choose a PDF or DOCX file, up to 10 MB.');
  }
  assert.deepEqual(chosen, ['cv.PDF', 'cv.docx']);
});

test('offline mode disables the upload, and continue waits for a resume', () => {
  const upload = props => find(resumeStep(props), el => el.type === 'input');
  assert.equal(upload({ offline: true }).props.disabled, true);
  assert.equal(upload({}).props.disabled, false);
  assert.equal(button(resumeStep({}), 'Continue').props.disabled, true);
  assert.equal(button(resumeStep({ resume: { name: 'cv.pdf' } }), 'Continue').props.disabled, false);
  let picked = null;
  button(resumeStep({ onChange: value => { picked = value; } }), 'Use a sample resume').props.onClick();
  assert.equal(picked.sample, true);
});
