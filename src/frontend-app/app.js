const { useEffect, useState } = React;
const h = React.createElement;
const API = window.CAREERGRAPH_API_URL ||
  (window.location.port === '5173' ? 'http://127.0.0.1:8000' : '/api');
const roles = [['DA','Data Analyst'],['DS','Data Scientist'],['MLE','Machine Learning Engineer'],['DE','Data Engineer']];
const levels = [['intern','Internship'],['campus','Campus hire'],['new_grad','New grad (0–2 years)']];
const stages = { queued:'Waiting to start', resume_parsing:'Reading your resume', retrieval:'Finding relevant jobs',
  matching:'Checking job requirements', recommendation:'Preparing recommendations', complete:'Loading your results' };
const actions = { apply:'Apply', reframe:'Reframe', build:'Build', needs_review:'Needs review', preliminary:'Candidate' };

function OfflineBanner() {
  return h('p', { className:'banner', role:'note' },
    h('strong', null, 'Offline demo mode. '),
    'No cloud credentials are configured, so the app uses the sample resume, ranks jobs by keywords only, ',
    'and marks requirements that need the AI judge as “could not be checked”.');
}

function ResumeStep({ resume, onChange, onNext, offline }) {
  const [error, setError] = useState('');
  function selectFile(event) {
    const file = event.target.files[0];
    if (!file) return;
    if (!/\.(pdf|docx)$/i.test(file.name) || !file.size || file.size > 10 * 1024 * 1024) {
      setError('Choose a PDF or DOCX file, up to 10 MB.');
      event.target.value = '';
      return;
    }
    setError(''); onChange(file);
  }
  return h('section', null,
    h('p', { className:'step' }, 'Step 1 of 2'),
    h('h1', null, 'Upload your resume'),
    h('label', { className:'upload' + (offline ? ' disabled' : '') },
      h('span', null, 'Choose a file'),
      h('small', null, offline ? 'Uploads need cloud credentials; use the sample resume in offline mode' :
        'PDF or DOCX · Up to 10 MB'),
      h('input', { type:'file', accept:'.pdf,.docx', onChange:selectFile, disabled:offline })
    ),
    resume && h('p', { className:'filename' }, resume.name),
    error && h('p', { role:'alert', className:'error' }, error),
    h('button', { className:'text-button', onClick:() => {
      setError(''); onChange({ name:'Sample resume', sample:true });
    } }, 'Use a sample resume'),
    h('div', { className:'actions' },
      h('button', { className:'primary', disabled:!resume, onClick:onNext }, 'Continue')
    )
  );
}

function Choices({ title, options, value, onChange }) {
  return h('fieldset', null,
    h('legend', null, title),
    h('p', { className:'note' }, 'Select one or more.'),
    options.map(([id,label]) => h('label', { className:'choice', key:id },
      h('input', { type:'checkbox', checked:value.includes(id), onChange:() =>
        onChange(value.includes(id) ? value.filter(x => x !== id) : [...value,id])
      }), label
    ))
  );
}

function PreferencesStep({ preferences, onChange, onBack, onMatch }) {
  return h('section', null,
    h('p', { className:'step' }, 'Step 2 of 2'),
    h('h1', null, 'Choose your preferences'),
    h(Choices, { title:'Job roles', options:roles, value:preferences.roles,
      onChange:roles => onChange({ ...preferences, roles }) }),
    h(Choices, { title:'Experience level', options:levels, value:preferences.levels,
      onChange:levels => onChange({ ...preferences, levels }) }),
    h('div', { className:'actions' },
      h('button', { onClick:onBack }, 'Back'),
      h('button', { className:'primary', disabled:!preferences.roles.length || !preferences.levels.length,
        onClick:onMatch }, 'View matches')
    )
  );
}

function JobCard({ job, model, levelNoteAbove }) {
  const isPreliminary = job.action === 'preliminary';
  const counts = [['review','to check'],['reframe','to show more'],['build','missing']]
    .map(([type, word]) => [job.notes.filter(note => note.type === type).length, word])
    .filter(([count]) => count).map(([count, word]) => `${count} ${word}`).join(' · ');
  return h('article', { className:'job-card' },
    h('div', { className:'card-top' },
      h('div', null, h('h2', null, job.title),
        h('p', { className:'job-meta' }, [job.company, job.location].filter(Boolean).join(' · '))),
      h('span', { className:'badge badge-' + job.action }, actions[job.action] || job.action)
    ),
    isPreliminary ? h('p', { className:'job-stats' }, 'Relevant candidate · Eligibility and requirements are still being checked.') :
      h('p', { className:'job-stats' }, 'Eligibility: ', h('strong', null, (job.eligibility || 'unknown').replace('_', ' ')),
        ' · Required coverage: ', h('strong', null,
          job.required_coverage == null ? 'Unable to assess' : Math.round(job.required_coverage * 100) + '%')),
    job.level_basis === 'unspecified' && !levelNoteAbove && h('p', { className:'note level-note' },
      'Experience level not confirmed from the posting; listed as entry level by default. Check the original posting before applying.'),
    job.quality_warning && h('p', { className:'warning' }, job.quality_warning),
    job.notes.length > 0 && h('details', { className:'job-notes' },
      h('summary', null, h('strong', null, 'Why this recommendation'), counts && ` · ${counts}`),
      h('ul', null, job.notes.map((note, i) =>
        h('li', { key:i }, h('strong', null, note.type === 'review' ? 'Check: ' :
          note.type === 'reframe' ? 'Show more: ' : 'Missing: '), note.text))),
      job.more_notes > 0 && h('p', { className:'note' }, `${job.more_notes} additional notes are omitted from this preview.`)
    ),
    job.related_skills && h('details', { className:'job-notes' },
      h('summary', null, h('strong', null, 'Related skills (experimental)')),
      h('p', { className:'note' }, `Postings that list ${job.related_skills.listed.join(', ')} often also list: `,
        h('strong', null, job.related_skills.often_also.map(item =>
          `${item.skill} ${Math.round(item.probability * 100)}%`).join(' · '))),
      // The API serves this model only while it passes its validation gate on the current postings.
      model && h('p', { className:'note' }, `Model check on the ${model.postings} unique postings of this job set: ` +
        `on average, its top 3 guesses find ${Math.round(model.recall_at_3 * 100)}% of the skills hidden from a ` +
        `posting; guessing the most common skills finds ${Math.round(model.baseline_recall_at_3 * 100)}%. ` +
        'This line is shown only when the model beats that baseline.')
    ),
    h('a', { className:'job-link', href:job.url, target:'_blank', rel:'noopener noreferrer' }, 'View original job ↗')
  );
}

const REACH = 'A job is within reach when its eligibility conditions do not rule you out and your resume ' +
  'covers at least half of its required qualifications.';

// "1 job would move to Apply, 2 jobs to Reframe": the jobs whose action the API says would change.
function wouldMove(jobs) {
  const moves = Object.keys(actions).map(action => [jobs.filter(job => job.if_closed === action).length, action])
    .filter(([count]) => count);
  return moves.map(([count, action], i) => `${count} job${count === 1 ? '' : 's'}` +
    `${i ? '' : ' would move'} to ${actions[action]}`).join(', ');
}

function PlanList({ title, hint, items, more, reach }) {
  return h('div', { className:'job-notes' },
    h('h3', null, title),
    h('p', { className:'note' }, hint),
    items.length === 0 ? h('p', { className:'note' }, 'Nothing to add for the jobs within reach.') :
      h('ul', null, items.map((item, i) => h('li', { key:i },
        h('strong', null, item.label),
        item.required_in ? ` · required in ${item.required_in} of ${reach}` :
          ` · nice to have in ${item.jobs.length} of ${reach}`,
        wouldMove(item.jobs) && h('div', { className:'then' }, `If your resume fully showed this: ${wouldMove(item.jobs)}.`),
        h('details', null,
          h('summary', null, `Which job${item.jobs.length === 1 ? '' : 's'}`),
          h('ul', { className:'job-meta' }, item.jobs.map(job => h('li', { key:job.job_id },
            `${job.company} – ${job.title}` + (job.priority === 'preferred' ? ' (nice to have)' : '') +
            (job.if_closed ? ` · ${actions[job.action]} → ${actions[job.if_closed]}` : '')))))))),
    more > 0 && h('p', { className:'note' }, `${more} more not shown.`));
}

function PlanPanel({ plan, offline }) {
  const reach = `${plan.within_reach} job${plan.within_reach === 1 ? '' : 's'} within reach`;
  return h('section', { className:'job-card', 'aria-label':'Your plan across jobs' },
    h('h2', null, 'Your plan across jobs'),
    plan.within_reach === 0 ? h('p', { className:'note' },
      'No job is within reach yet, so there is no plan across jobs. ', REACH,
      offline && ' This is an offline run: the AI judge was not called, so most requirements could not be checked.') :
      h(React.Fragment, null,
        h('p', { className:'note' }, `Based on your ${reach}.`),
        h('details', null, h('summary', null, 'What does “within reach” mean?'),
          h('p', { className:'note' }, REACH)),
        [...plan.show_on_resume, ...plan.to_build].some(item => wouldMove(item.jobs)) &&
          h('details', null, h('summary', null, 'How is “would move” worked out?'),
            h('p', { className:'note' }, 'The rules that set the action on each job card are applied again, with ' +
              'this one requirement counted as fully met. A short mention on your resume may not be enough for ' +
              'that. It is given only where the plan item is a whole requirement sentence of the posting, not a ' +
              'single named skill. It is not a prediction of a hiring decision.')),
        h(PlanList, { title:'Show what you already have', reach, items:plan.show_on_resume,
          more:plan.more_show_on_resume,
          hint:'These skills are only in your skills section. Add one bullet that uses each one.' }),
        h(PlanList, { title:'Learn or get experience', reach, items:plan.to_build, more:plan.more_to_build,
          hint:'Your resume does not show these yet.' })));
}

const jobCount = count => `${count} job${count === 1 ? '' : 's'}`;

// One entry per resume line, most-cited first: the requirements the matcher cites it for, and in which jobs.
function citedLines(resume) {
  return resume.lines.map(line => {
    const cites = resume.cites.filter(cite => cite.lines.includes(line.id));
    return { ...line, cites, jobs: new Set(cites.map(cite => cite.job_id)) };
  }).sort((a, b) => b.jobs.size - a.jobs.size);   // the sort is stable: equal counts keep the resume's order
}

function ResumePanel({ resume, offline }) {
  const total = resume.jobs.length;
  const text = Object.fromEntries(resume.lines.map(line => [line.id, line.text]));
  const name = Object.fromEntries(resume.jobs.map(job => [job.job_id, `${job.company} – ${job.title.trim()}`]));
  return h('section', { className:'job-card', 'aria-label':'Your resume, line by line' },
    h('h2', null, 'Your resume, line by line'),
    resume.cites.length === 0 ? h('p', { className:'note' },
      'The matcher cited none of your resume lines for these jobs.',
      offline && ' This is an offline run: the AI judge was not called, so no line could be checked.') :
      h(React.Fragment, null,
        h('p', { className:'note' }, `Each line of your resume, with the number of jobs (of the ${total} checked) ` +
          'where the matcher cites it as evidence that you meet a requirement. One square is one job, best match first.'),
        h('details', null, h('summary', null, 'How to read this'),
          h('p', { className:'note' }, 'The AI judge reads each requirement of a posting together with your ' +
            'resume. When it marks a requirement as met, it names the lines it used. Those are the citations ' +
            'counted here. Soft-skill requirements, such as communication, are not counted. A citation is the ' +
            'judge’s reading, not a proof: open “Which requirements” to check it. A line with few citations is ' +
            'not a bad line. It means that few of these jobs ask for what it shows.')),
        h('ul', { className:'lines' }, citedLines(resume).map(line => h('li', { key:line.id },
          h('p', null, line.text),
          // The squares repeat the count below them, so screen readers skip them.
          h('div', { className:'strip', 'aria-hidden':true }, resume.jobs.map(job =>
            h('span', { key:job.job_id, title:name[job.job_id], className:line.jobs.has(job.job_id) ? 'cited' : null }))),
          h('p', { className:'note' }, line.jobs.size ? `Cited in ${line.jobs.size} of ${jobCount(total)}` :
            `Not cited in ${total === 1 ? 'this job' : `these ${total} jobs`}`),
          line.cites.length > 0 && h('details', null,
            h('summary', null, `Which requirement${line.cites.length === 1 ? '' : 's'}`),
            h('ul', { className:'job-meta' }, line.cites.map((cite, i) => h('li', { key:i },
              `${name[cite.job_id]}: “${cite.quote}”`, cite.priority === 'preferred' && ' (nice to have)',
              // The judge decides on all the lines it cites together, so the others are named too.
              cite.lines.length > 1 && ' · cited together with: ' +
                cite.lines.filter(id => id !== line.id).map(id => `“${text[id]}”`).join(', ')))))))))
  );
}

function MatchesPage({ onBack, onFresh, reused, run, result, error, offline }) {
  const [tab, setTab] = useState('jobs');
  const isPreliminary = result?.phase === 'preliminary';
  const isPartial = result?.phase === 'partial';
  // No tabs when a plan can never come: no jobs, or a complete result saved without a plan.
  const showTabs = result?.jobs.length > 0 && (result.phase !== 'complete' || Boolean(result.plan));
  const planReady = showTabs && result.phase === 'complete';
  // The same level note on every card is noise: when it applies to all of them, it is shown once above.
  const levelNoteAbove = result?.jobs.length > 1 && result.jobs.every(job => job.level_basis === 'unspecified');
  // A fresh run keeps this page mounted, so a stale 'plan' choice falls back to the jobs.
  // A result saved before the resume tab existed has no "resume" part.
  const resumeReady = planReady && Boolean(result.resume);
  const shown = planReady && tab === 'plan' ? 'plan' : resumeReady && tab === 'resume' ? 'resume' : 'jobs';
  const top = resumeReady && citedLines(result.resume)[0];
  return h('section', { className:'results-page' },
    h('button', { className:'text-button', onClick:onBack }, '← Back to preferences'),
    h('h1', null, 'Matches'),
    error && h('p', { role:'alert', className:'error' }, error),
    !error && !result && h('div', { className:'loading', role:'status' },
      h('p', null, stages[run?.stage] || 'Starting your match'),
      h('p', { className:'note' }, 'Candidates will appear after your resume is read.')),
    result && h(React.Fragment, null,
      reused && h('p', { className:'warning' },
        'Showing a saved result for this exact resume and preferences. ',
        h('button', { className:'text-button', onClick:onFresh }, 'Run fresh matching')),
      isPreliminary ? h('div', { className:'loading', role:'status' },
        h('strong', null, 'Preliminary candidates'),
        h('p', { className:'note' }, `${result.candidate_count} candidates found · Showing ${result.showing}. Detailed matching is running in the background; these are not recommendations yet.`),
        error && h('p', { className:'error' }, 'Detailed matching stopped. These candidates remain unverified.')) :
        h('p', { className:'note result-count' }, isPartial ?
          `${result.total_matched} of ${result.candidate_count} jobs checked · Showing ${result.showing}. Recommendations may change as more jobs finish.` :
          `${result.total_matched} jobs checked · Showing ${result.showing}`),
      top && top.jobs.size > 0 && h('p', { className:'headline' }, 'Your most-cited resume line: ',
        h('strong', null, `“${top.text}”`),
        ` The matcher cites it in ${top.jobs.size} of ${jobCount(result.resume.jobs.length)} checked. `,
        h('button', { className:'text-button', onClick:() => setTab('resume') }, 'See every line')),
      // ponytail: each tab is a plain button reached with the Tab key; add arrow-key movement if more tabs come.
      showTabs && h('div', { className:'tabs', role:'tablist' },
        h('button', { role:'tab', 'aria-selected':shown === 'jobs', onClick:() => setTab('jobs') }, 'Jobs'),
        h('button', { role:'tab', 'aria-selected':shown === 'plan', disabled:!planReady, onClick:() => setTab('plan') },
          planReady ? 'Plan' : 'Plan (after all jobs are checked)'),
        resumeReady && h('button', { role:'tab', 'aria-selected':shown === 'resume', onClick:() => setTab('resume') },
          'Your resume')),
      // Both panels stay in the page (one hidden), so opened details survive a tab switch.
      planReady && h('div', { role:'tabpanel', hidden:shown !== 'plan' }, h(PlanPanel, { plan:result.plan, offline })),
      resumeReady && h('div', { role:'tabpanel', hidden:shown !== 'resume' },
        h(ResumePanel, { resume:result.resume, offline })),
      h('div', { role:showTabs ? 'tabpanel' : null, hidden:shown !== 'jobs' },
        levelNoteAbove && h('p', { className:'note level-note' }, 'Experience level is not confirmed from any of ' +
          'these postings; they are listed as entry level by default. Check the original posting before applying.'),
        result.jobs.length === 0 ? h('p', null, 'No jobs match these role and experience selections.') :
          result.jobs.map(job => h(JobCard, { key:job.job_id, job, model:result.skill_model, levelNoteAbove })))
    )
  );
}

function App() {
  const [page,setPage] = useState('resume');
  const [resume,setResume] = useState(null);
  const [preferences,setPreferences] = useState({ roles:[], levels:[] });
  const [run,setRun] = useState(null);
  const [result,setResult] = useState(null);
  const [reused,setReused] = useState(false);
  const [error,setError] = useState('');
  const [mode,setMode] = useState(null);
  const [catalog,setCatalog] = useState(null);

  useEffect(() => {
    fetch(`${API}/health`).then(response => response.json())
      .then(body => setMode(body.mode || 'online')).catch(() => setMode('unreachable'));
    fetch(`${API}/catalog`).then(response => response.ok ? response.json() : null)
      .then(body => setCatalog(body)).catch(() => setCatalog(null));
  }, []);

  async function readResponse(response) {
    const body = await response.json();
    if (!response.ok) throw new Error(typeof body.detail === 'string' ? body.detail : 'The request failed.');
    return body;
  }

  async function startMatching(fresh = false) {
    setPage('matches'); setRun(null); setResult(null); setError(''); setReused(false);
    const form = new FormData();
    if (fresh) form.append('fresh', 'true');
    if (resume.sample) form.append('sample_resume', 'true');
    else form.append('resume_file', resume);
    preferences.roles.forEach(value => form.append('role_families', value));
    preferences.levels.forEach(value => form.append('levels', value));
    try {
      const created = await readResponse(await fetch(`${API}/runs`, { method:'POST', body:form }));
      setReused(Boolean(created.reused));
      setRun(created);
    } catch (err) { setError(err.message || 'Could not start matching.'); }
  }

  useEffect(() => {
    if (!run?.run_id || (run.status === 'complete' && result?.phase === 'complete') ||
        run.status === 'failed' || error || page !== 'matches') return;
    let active = true;
    async function poll() {
      try {
        const state = await readResponse(await fetch(`${API}/runs/${run.run_id}`));
        if (!active) return;
        setRun(state);
        if (state.status === 'failed') setError(state.message || 'Matching could not be completed.');
        if (state.status === 'complete' || state.stage === 'matching' || state.stage === 'recommendation') {
          const response = await fetch(`${API}/runs/${run.run_id}/result`);
          if (response.status !== 409) {
            const data = await readResponse(response);
            if (active) setResult(data);
          }
        }
      } catch (err) { if (active) setError(err.message || 'Could not load the result.'); }
    }
    poll();
    const timer = setInterval(poll, 3000);
    return () => { active = false; clearInterval(timer); };
  }, [run?.run_id, run?.status, result?.phase, error, page]);

  return h(React.Fragment, null,
    h('header', null, 'CareerGraph', h('span', null, 'Demo')),
    h('main', { className:page === 'matches' ? 'wide' : '' },
      mode === 'offline' && h(OfflineBanner),
      mode === 'unreachable' && h('p', { role:'alert', className:'error' },
        'The CareerGraph API is not reachable. Start it with `docker compose up` and reload this page.'),
      page === 'resume' && h(ResumeStep, { resume, onChange:setResume, onNext:() => setPage('preferences'),
        offline:mode === 'offline' }),
      page === 'preferences' && h(PreferencesStep, { preferences, onChange:setPreferences,
        onBack:() => setPage('resume'), onMatch:() => startMatching(false) }),
      page === 'matches' && h(MatchesPage, { onBack:() => setPage('preferences'),
        onFresh:() => startMatching(true), reused, run, result, error, offline:mode === 'offline' })
    ),
    catalog && h('footer', { className:'catalog' },
      `Job catalog: ${catalog.job_count} jobs · ${catalog.release_id === 'legacy_baseline'
        ? 'development baseline' : `release ${catalog.release_id}`}`)
  );
}
ReactDOM.createRoot(document.getElementById('root')).render(h(App));
