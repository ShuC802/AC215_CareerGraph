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

function noteCounts(job) {
  return [['review','to check'],['reframe','to show more'],['build','missing']]
    .map(([type, word]) => [job.notes.filter(note => note.type === type).length, word])
    .filter(([count]) => count).map(([count, word]) => `${count} ${word}`).join(' · ');
}

function JobCard({ job, levelNoteAbove, selected, onSelect, lines }) {
  const isPreliminary = job.action === 'preliminary';
  const listed = job.related_skills?.listed;
  const counts = noteCounts(job);
  function open() { onSelect(job); }
  return h('article', { className:'job-card' + (onSelect ? ' selectable' : '') + (selected ? ' selected' : ''),
    onClick:onSelect ? event => {
      if (!event.target.closest('details, a, button') && !window.getSelection()?.toString()) open();
    } : undefined },
    h('div', { className:'card-top' },
      h('div', null, h('h2', null, onSelect ?
        h('button', { className:'job-title', onClick:open }, job.title) : job.title),
        h('p', { className:'job-meta' }, [job.company, job.location].filter(Boolean).join(' · '))),
      h('span', { className:'badge badge-' + job.action }, actions[job.action] || job.action)
    ),
    isPreliminary ? h('p', { className:'job-stats' }, 'Relevant candidate · Eligibility and requirements are still being checked.') :
      h('p', { className:'job-stats' }, 'Eligibility: ', h('strong', null, (job.eligibility || 'unknown').replace('_', ' ')),
        ' · Required coverage: ', h('strong', null,
          job.required_coverage == null ? 'Unable to assess' : Math.round(job.required_coverage * 100) + '%'),
        job.match_score != null && h(React.Fragment, null, ' · Weighted match: ',
          h('strong', null, Math.round(job.match_score * 100) + '%'))),
    job.level_basis === 'unspecified' && !levelNoteAbove && h('p', { className:'note level-note' },
      'Experience level not confirmed from the posting; listed as entry level by default. Check the original posting before applying.'),
    job.quality_warning && h('p', { className:'warning' }, job.quality_warning),
    job.notes.length > 0 && h('details', { className:'job-notes' },
      h('summary', null, h('strong', null, 'Why this recommendation'), counts && ` · ${counts}`),
      h('ul', { className:'card-advice' }, jobSteps(job).slice(0, job.notes.length).map((note, i) =>
        h(AdviceItem, { key:i, job, note, lines, prefix:note.type === 'review' ? 'Check: ' :
          note.type === 'reframe' ? 'Show more: ' : 'Missing: ' }))),
      job.more_notes > 0 && h('p', { className:'note' }, `${job.more_notes} additional notes are omitted from this preview.`)
    ),
    job.related_skills && h('details', { className:'job-notes' },
      h('summary', null, h('strong', null, 'Related skills (experimental)')),
      h('p', { className:'note' }, `Postings that list ${listed.slice(0, 3).join(', ')}`,
        listed.length > 3 && ` and ${listed.length - 3} more skills`, ' often also list: ',
        h('strong', null, job.related_skills.often_also.slice(0, 3).map(item =>
          `${item.skill} ${Math.round(item.probability * 100)}%`).join(' · ')))
    ),
    h('div', { className:'job-actions' },
      onSelect && h('button', { className:'plan-link', onClick:open }, 'View plan →'),
      h('a', { className:'job-link', href:job.url, target:'_blank', rel:'noopener noreferrer' }, 'View original job ↗'))
  );
}

function JobList({ result, levelNoteAbove, selected, onSelect }) {
  const [filter, setFilter] = useState('all');
  const jobs = result.jobs;
  const filtered = filter === 'all' ? jobs : jobs.filter(job => job.action === filter);
  return h(React.Fragment, null,
    result.phase === 'complete' && jobs.length > 0 &&
      h('div', { className:'filters', role:'group', 'aria-label':'Filter shown jobs by action' },
        ['all', 'apply', 'reframe', 'build', 'needs_review'].map(key => {
          const count = key === 'all' ? jobs.length : jobs.filter(job => job.action === key).length;
          return h('button', { key, 'aria-pressed':filter === key, disabled:!count, onClick:() => setFilter(key) },
            actions[key] || 'All', ' ', h('span', null, count));
        })),
    levelNoteAbove && h('p', { className:'note level-note' }, 'Experience level is not confirmed from any of ' +
      'these postings. They are listed as entry level by default. Check the original posting before applying.'),
    jobs.length === 0 ? h('p', null, 'No jobs match these role and experience selections.') :
      filtered.map(job => h(JobCard, { key:job.job_id, job, levelNoteAbove, onSelect, lines:result.resume?.lines,
        selected:job.job_id === selected?.job_id })));
}

const REACH = 'A job is within reach when eligibility checks do not rule you out and your weighted match ' +
  'score is at least 50%. This score gives more weight to the most important requirements for the role.';

// "1 job would move to Apply, 2 jobs to Reframe": the jobs whose action the API says would change.
function wouldMove(jobs) {
  const moves = Object.keys(actions).map(action => [jobs.filter(job => job.if_closed === action).length, action])
    .filter(([count]) => count);
  return moves.map(([count, action], i) => `${count} job${count === 1 ? '' : 's'}` +
    `${i ? '' : ' would move'} to ${actions[action]}`).join(', ');
}

function priorityNote(priority) {
  if (priority === 'duty') return ' (responsibility)';
  return priority === 'preferred' ? ' (nice to have)' : '';
}

function priorityCounts(item, reach) {
  const counts = [[item.required_in, 'required'], [item.jobs.filter(job => job.priority === 'preferred').length, 'nice to have'],
    [item.jobs.filter(job => job.priority === 'duty').length, 'responsibility']];
  const labels = counts.filter(([n]) => n).map(([n, name]) => `${name} in ${n}`);
  return labels.length === 1 ? `${labels[0]} of ${reach}` : labels.join(', ');
}

function checkProps(checks, key) {
  return { type:'checkbox', checked:Boolean(checks?.values[key]), onChange:() => checks.toggle(key) };
}

function PlanList({ title, hint, items, more, reach, topics, onPractice, checks }) {
  return h('div', { className:'job-notes' },
    h('h3', null, title),
    h('p', { className:'note' }, hint),
    items.length === 0 ? h('p', { className:'note' }, 'No additional skills in this group.') :
      h('ul', { className:'checklist' }, items.map((item, i) => h('li', { key:i },
        h('div', { className:'task' },
          h('label', null, h('input', checkProps(checks, JSON.stringify([title, item.label]))),
            h('span', null, h('strong', null, item.label), ' · ', priorityCounts(item, reach))),
          topics.includes(item.label) && h('button', { className:'text-button', onClick:() => onPractice(item.label),
            'aria-label':`Practice ${item.label}` }, 'Practice →')),
        wouldMove(item.jobs) && h('div', { className:'then' }, `If your resume fully showed this: ${wouldMove(item.jobs)}.`),
        h('details', null,
          h('summary', null, `Which job${item.jobs.length === 1 ? '' : 's'}`),
          h('ul', { className:'job-meta' }, item.jobs.map(job => h('li', { key:job.job_id },
            `${job.company} – ${job.title}` + priorityNote(job.priority) +
            (job.if_closed ? ` · ${actions[job.action]} → ${actions[job.if_closed]}` : '')))))))),
    more > 0 && h('p', { className:'note' }, `${more} more not shown.`));
}

// Use a short action for the checklist. The original wording stays under Details.
function taskTitle(note) {
  if (note.task) return note.task;
  const raw = note.text;
  if (/^Not eligible:/i.test(raw)) return 'Review the eligibility restriction.';
  if (/could not be checked automatically/.test(raw)) return 'Review the unchecked requirements in the posting.';
  const quote = note.quotes?.[0] || raw.replace(/^Please confirm — |^Soft skill, [^:]+: /, '').split(' — ')[0];
  const subject = quote.replace(/\s+/g, ' ').replace(/^["“]|[.“”"]+$|\s*\(nice to have\)$/g, '')
    .replace(/^(?:bonus(?: points)?|note|preferred|nice to have):\s*/i, '').trim();
  if (note.type === 'review') {
    const checks = [];
    const sources = (note.quotes || [subject]).join(' ');
    if (/\b(degree|bachelor|master'?s|PhD)\b/i.test(sources)) checks.push('degree', 'field of study');
    if (/work authori[sz]|sponsorship|authori[sz]ed to work/i.test(sources)) checks.push('work authorization');
    if (/available (during|from|for)|internship (dates|program|period)/i.test(sources)) checks.push('availability');
    if (checks.length) return 'Check your ' + new Intl.ListFormat('en').format(checks) + '.';
    if (/\b(onsite|on-site|hybrid)\b/i.test(subject)) return 'Confirm you can meet the on-site schedule.';
    if (/posting .*remain open/i.test(subject)) return 'Check whether applications are still open.';
  }
  const interest = subject.match(/\binterest in (?:understanding )?(.+)/i);
  const experience = /^(experience (working )?(with|in)|familiarity with|knowledge of|exposure to|proficiency in|comfort with) /i;
  let title = subject;
  if (interest) {
    title = (interest[1].startsWith('how ') ? 'Discuss ' : 'Explain your interest in ') + interest[1].split(' and ensuring ')[0];
  } else if (note.type === 'reframe' && /^ability to /i.test(subject)) {
    const action = subject.replace(/^ability to /i, '').split(',')[0];
    title = 'Show how you ' + action.replace(/^write clearly to explain (.+)$/i, 'explain $1 in writing');
  } else if (note.skills?.length) {
    const skills = note.skills.map(skill => skill === 'visualization' && /data visualization/i.test(subject)
      ? 'data visualization' : skill);
    const list = new Intl.ListFormat('en', { type:/\bor\b/i.test(subject) ? 'disjunction' : 'conjunction' });
    title = (note.type === 'build' ? 'Practice ' : 'Describe your work with ') + list.format(skills);
  } else if (experience.test(subject)) {
    title = subject.replace(experience, note.type === 'build' ? 'Get experience with ' : 'Describe your experience with ');
  } else if (quote === raw && raw.length <= 82) return raw;
  if (title.length > 82) {
    const first = title.split(/\s*[;(]|\s+such as\s+|\.\s/)[0].trim();
    const cut = title.slice(0, 81).replace(/\s+\S*$/, '').replace(/(?:,|\s+(?:and|or|in|with|to|for|the))+$/i, '');
    title = first.length >= 12 && first.length <= 82 ? first : cut + '…';
  }
  return /[.…!?]$/.test(title) ? title : title + '.';
}

function AdviceItem({ job, note, lines = [], checks, onPractice, prefix }) {
  const title = taskTitle(note);
  const bullets = lines.filter(line => note.cites?.includes(line.id));
  const quotes = note.quotes || [];
  let why = note.text === title ? '' : note.text;
  if (quotes.length) {
    if (why.startsWith('Soft skill, ')) why = 'Use an example in your cover letter or interview.';
    else if (why.startsWith('Please confirm — ') && quotes.every(q => why.includes(q))) why = '';
    else if (!why.startsWith('Please confirm — ')) {
      // The cited bullet and requirement are shown in full below the reason.
      why = why.replace(/^.*? — /, '').replace(/^not shown: /, '');
      if (bullets.length) why = why.replace(/^partly shown in [\w.]+ ".*?": /, '');
    }
  }
  const details = Boolean(why || quotes.length || bullets.length);
  return h('li', { className:'advice' + (details ? ' expandable' : '') },
    h('div', { className:'task' }, checks ? h('label', null,
      h('input', checkProps(checks, JSON.stringify([job.job_id, note.text]))), h('span', null, title)) :
      h('span', null, prefix && h('strong', null, prefix), title)),
    details && h('details', { className:'support' },
      h('summary', null, 'Details'),
      h('div', { className:'evidence' },
        why && h('p', null, why),
        quotes.length > 0 && h('strong', null, note.text.includes('(nice to have)') ? 'Job posting · Preferred' : 'Job posting'),
        quotes.map(quote => h('blockquote', { key:quote }, quote)),
        bullets.length > 0 && h('strong', null, 'Your resume'),
        bullets.map(line => h('blockquote', { key:line.id }, line.text)))),
    onPractice && note.skills?.length > 0 && h('div', { className:'step-links' }, note.skills.map(skill =>
      h('button', { key:skill, className:'text-button', onClick:() => onPractice(skill) }, 'Practice ' + skill + ' →'))));
}

// Partial evidence is useful for editing a resume, but does not count as a supported requirement.
function Reframes({ jobs, lines, resume, onResume, checks }) {
  const groups = jobs.map(job => ({ job, notes:jobSteps(job).filter(n => n.type === 'reframe') }))
    .filter(group => group.notes.length);
  if (!groups.length) return null;
  return h('div', { className:'reframes' },
    h('h3', null, resume ? 'What to reframe' : 'Show more on your resume'),
    groups.map(({ job, notes }) => {
      const content = h(React.Fragment, null,
        h('ul', { className:'checklist' }, notes.map(note =>
          h(AdviceItem, { key:note.text, job, note, lines, checks }))),
        onResume && h('button', { className:'text-button', onClick:() => onResume(job) }, 'Review resume →'));
      return groups.length === 1 && jobs.length === 1 ? h('div', { key:job.job_id }, content) :
        h('details', { key:job.job_id }, h('summary', null,
          job.company + ' · ' + job.title + ' · ' + notes.length + (notes.length === 1 ? ' edit' : ' edits')), content);
    }));
}
function PlanPanel({ plan, offline, topics = [], onPractice, jobs = [], onResume, checks, lines }) {
  const reach = `${plan.within_reach} job${plan.within_reach === 1 ? '' : 's'} within reach`;
  return h('section', { className:'job-card', 'aria-label':'Your plan across jobs' },
    h('h2', null, 'Your next steps'),
    h(Reframes, { jobs, lines, onResume, checks }),
    plan.within_reach === 0 ? h('p', { className:'note' },
      'No job is within reach yet. Open a job’s plan to see its individual steps. ', REACH,
      offline && ' This is an offline run: the AI judge was not called, so most requirements could not be checked.') :
      h(React.Fragment, null,
        h('h3', null, 'Priorities across jobs'),
        h('p', { className:'note' }, `Based on your ${reach}. Check off each step as you go. Checks last for this session.`),
        h('details', null, h('summary', null, 'What does “within reach” mean?'),
          h('p', { className:'note' }, REACH)),
        [...plan.show_on_resume, ...plan.to_build].some(item => wouldMove(item.jobs)) &&
          h('details', null, h('summary', null, 'How is “would move” worked out?'),
            h('p', { className:'note' }, 'The rules that set the action on each job card are applied again, with ' +
              'work experience that fully demonstrates this requirement. This estimate applies to whole ' +
              'requirements only. It is not a prediction of a hiring decision.')),
        plan.show_on_resume.length > 0 && h(PlanList, { title:'Skills to name explicitly', reach, topics, checks, items:plan.show_on_resume,
          more:plan.more_show_on_resume,
          onPractice, hint:'Your resume may describe this work in other words. Name the skill in a relevant bullet if accurate.' }),
        h(PlanList, { title:'Learn or get experience', reach, topics, checks, items:plan.to_build, more:plan.more_to_build,
          onPractice, hint:'Your resume lacks a clear example. Practice the skill or add a project that demonstrates it.' })));
}

// The card explains individual requirements. The plan can name several skills for one of them.
function jobSteps(job) {
  const steps = job.notes.map(note => ({ ...note, skills:[] }));
  for (const [key, type] of [['show_on_resume','reframe'], ['to_build','build']]) {
    for (const item of job.plan?.[key] || []) {
      let step = steps.find(s => s.type === type && item.requirement_ids?.some(id => s.cites?.includes(id)));
      if (!step) {
        const where = item.jobs?.find(entry => entry.job_id === job.job_id);
        const label = type === 'reframe' ? `Name “${item.label}” in a bullet if it describes your work.` : item.label;
        step = { type, text:label + priorityNote(where?.priority), skills:[] };
        steps.push(step);
      }
      if (job.practice_skills?.includes(item.label)) step.skills.push(item.label);
    }
  }
  return steps;
}

function JobPlan({ job, onResume, onPractice, onInterview, checks, lines }) {
  const steps = jobSteps(job);
  const action = job.eligibility === 'not_met' ? 'needs_review' : job.action;
  const advice = {
    apply:'Your experience looks like a match. Confirm any open questions before applying.',
    reframe:'Make your relevant work easier to find before applying.',
    build:'Start with the gaps below. Practice a skill or add a project that demonstrates it.',
    needs_review:'Check the posting before deciding whether to apply.'
  };
  return h('section', { className:'job-card job-plan', 'aria-label':'Plan for this job' },
    h('h2', null, 'Your next steps'),
    h('p', { className:'note' }, advice[action]),
    job.quality_warning && h('p', { className:'warning' }, job.quality_warning),
    h('div', { className:'job-actions' },
      action === 'apply' && onInterview && h('button', { className:'plan-link', onClick:onInterview }, 'Mock interview →'),
      action === 'reframe' && onResume && h('button', { className:'plan-link', onClick:onResume }, 'Review resume →'),
      action === 'build' && onPractice && job.practice_skills?.length > 0 && h('button', { className:'plan-link',
        onClick:() => onPractice(job.practice_skills[0]) }, 'Practice a skill →'),
      h('a', { className:'job-link', href:job.url, target:'_blank', rel:'noopener noreferrer' }, 'View original job ↗')),
    [['review','Check before applying'], ['reframe','Show more on your resume'], ['build','Build experience']]
      .map(([type, title]) => {
        const items = steps.filter(step => step.type === type);
        if (!items.length) return null;
        return h('div', { key:type, className:'job-notes' }, h('h3', null, title),
          type === 'reframe' && action !== 'reframe' && onResume &&
            h('button', { className:'text-button', onClick:onResume }, 'Review resume →'),
          h('ul', { className:'checklist' }, items.map((note, i) =>
            h(AdviceItem, { key:i, job, note, lines, checks, onPractice }))));
      }),
    job.more_notes > 0 && h('p', { className:'note' },
      `${job.more_notes} more note${job.more_notes === 1 ? '' : 's'} omitted. Check the posting for the full requirements.`));
}

const jobCount = count => `${count} job${count === 1 ? '' : 's'}`;

// One entry per resume line, most-cited first: the requirements the matcher cites it for, and in which jobs.
function citedLines(resume) {
  return resume.lines.map(line => {
    const cites = resume.cites.filter(cite => cite.lines.includes(line.id));
    return { ...line, cites, jobs: new Set(cites.map(cite => cite.job_id)) };
  }).sort((a, b) => b.jobs.size - a.jobs.size);   // the sort is stable: equal counts keep the resume's order
}

function ResumePanel({ resume, offline, jobs = [], selected }) {
  const cites = selected ? resume.cites.filter(cite => cite.job_id === selected.job_id) : resume.cites;
  const total = selected ? 1 : resume.jobs.length;
  const text = Object.fromEntries(resume.lines.map(line => [line.id, line.text]));
  const name = Object.fromEntries(resume.jobs.map(job => [job.job_id, `${job.company} – ${job.title.trim()}`]));
  return h('section', { className:'job-card', 'aria-label':'Your resume, line by line' },
    h('h2', null, 'Your resume, line by line'),
    h(Reframes, { jobs:selected ? [selected] : jobs, lines:resume.lines, resume:true }),
    h('h3', null, selected ? 'What your resume already shows' : 'Where your experience matches'),
    cites.length === 0 ? h('p', { className:'note' },
      selected ? 'No resume lines were cited for a fully met requirement in this job.' :
        'The matcher cited none of your resume lines for these jobs.',
      offline && ' This is an offline run: the AI judge was not called, so no line could be checked.') :
      h(React.Fragment, null,
        !selected && h('p', { className:'note' },
          `Each bar shows how many of the ${total} checked jobs cite that line for a requirement you meet.`),
        h('details', null, h('summary', null, 'How to read this'),
          h('p', { className:'note' }, 'The AI judge reads each requirement of a posting together with your ' +
            'resume. When it marks a requirement as met, it names the lines it used. Those are the citations ' +
            'counted here. Soft-skill requirements, such as communication, are not counted. A citation is the ' +
            'judge’s reading, not a proof: open “Which requirements” to check it. A line with few citations is ' +
            'not a bad line. It means that few of these jobs ask for what it shows.')),
        h('ul', { className:'lines' }, citedLines({ ...resume, cites }).filter(line => !selected || line.cites.length)
          .map(line => h('li', { key:line.id },
          h('p', null, line.text),
          !selected && h('div', { className:'coverage' },
            h('div', { className:'meter', 'aria-hidden':true },
              h('span', { style:{ width:`${100 * line.jobs.size / total}%` } })),
            h('span', { className:'note' }, line.jobs.size ? `Cited in ${line.jobs.size} of ${jobCount(total)}` :
              `Not cited in ${total === 1 ? 'this job' : `these ${total} jobs`}`)),
          line.cites.length > 0 && h('details', null,
            h('summary', null, `Which requirement${line.cites.length === 1 ? '' : 's'}`),
            h('ul', { className:'job-meta' }, line.cites.map((cite, i) => h('li', { key:i },
              selected ? `“${cite.quote}”` : `${name[cite.job_id]}: “${cite.quote}”`, priorityNote(cite.priority),
              // The judge decides on all the lines it cites together, so the others are named too.
              cite.lines.length > 1 && ' · cited together with: ' +
                cite.lines.filter(id => id !== line.id).map(id => `“${text[id]}”`).join(', ')))))))))
  );
}

// The coach can include short code examples. Render those as text, never as HTML.
function messageText(value) {
  return value.split(/(\x60[^\x60\n]+\x60)/g).map((part, i) =>
    i % 2 ? h('code', { key:i }, part.slice(1, -1)) : part);
}

function Exchange({ turn, speaker }) {
  return h(React.Fragment, null,
    h('div', { className:'coach-message' }, h('strong', null, speaker),
      turn.feedback && h('p', null, messageText(turn.feedback)),
      h('p', { className:'question' }, messageText(turn.question))),
    turn.answer && h('div', { className:'user-message' }, h('strong', null, 'You'), h('p', null, turn.answer)));
}

function skillOptions(skills, overviewPlan) {
  const option = label => h('option', { key:label }, label);
  if (!overviewPlan) return skills.map(option);
  const visible = new Set([...overviewPlan.to_build, ...overviewPlan.show_on_resume].map(item => item.label));
  const first = skills.filter(skill => visible.has(skill));
  const more = skills.filter(skill => !visible.has(skill)).sort((a, b) => a.localeCompare(b));
  if (!first.length || !more.length) return [...first, ...more].map(option);
  return h(React.Fragment, null,
    h('optgroup', { label:'From your plan' }, first.map(option)),
    h('optgroup', { label:'More skills from your matches' }, more.map(option)));
}

function PracticePanel({ skills, overviewPlan, roles, mode, topic, jobId, onChoice, runId, offline }) {
  const [history, setHistory] = useState([]);
  const [reply, setReply] = useState(null);
  const [recap, setRecap] = useState(null);
  const [answer, setAnswer] = useState('');
  const [pending, setPending] = useState(null);
  const [error, setError] = useState('');
  const chat = React.useRef(null);
  const input = React.useRef(null);
  const interview = mode === 'interview';
  const speaker = interview ? 'Interviewer' : 'Tutor';
  const busy = pending !== null;

  useEffect(() => {
    if (chat.current) chat.current.scrollTop = chat.current.scrollHeight;
    if (reply && !busy) input.current?.focus({ preventScroll:true });
  }, [reply, busy, recap]);
  useEffect(() => {
    if (!chat.current) return;
    const log = chat.current;
    const resize = new ResizeObserver(() => { log.scrollTop = log.scrollHeight; });
    resize.observe(log);
    return () => resize.disconnect();
  }, [Boolean(reply)]);

  function reset() {
    setReply(null); setRecap(null); setHistory([]); setAnswer(''); setError('');
  }

  async function send({ shortcut, finish = false } = {}) {
    const message = shortcut || answer.trim();
    if (busy || recap || (reply && !finish && !message) || (finish && (!history.length || message))) return;
    const turns = reply && !finish ? [...history,
      { question:reply.question, feedback:reply.feedback || '', answer:message }] : history;
    setPending({ message, finish }); setError('');
    try {
      const response = await fetch(API + '/runs/' + runId + '/practice', {
        method:'POST', headers:{ 'Content-Type':'application/json' },
        // Keep the full conversation here and bound the model's context independently.
        body:JSON.stringify({ mode, topic, job_id:jobId, history:turns.slice(-10), finish }),
        signal:AbortSignal.timeout(30000)
      });
      if (!response.ok) throw new Error();
      const next = await response.json();
      if (finish) setRecap(next);
      else {
        setHistory(turns); setReply(next);
        if (!shortcut) setAnswer('');
      }
    } catch {
      setError('Could not reach the coach. Please try again.');
    } finally { setPending(null); }
  }

  const demo = (reply?.offline ?? offline) && h('p', { className:'banner' },
    'Offline demo. The prompts are preset and cannot assess your replies.');
  const alert = error && h('p', { role:'alert', className:'error' }, error);
  if (!reply) return h('section', { className:'job-card practice', 'aria-label':'Learn and practice' },
    h('h2', null, 'What would you like to practice?'),
    h('div', { className:'modes', role:'group', 'aria-label':'Practice mode' },
      [['learn', 'Guided practice', skills.length ? 'Learn by doing. Ask questions or try a worked example at your own pace.' :
        'No named skills were found for this selection.', skills.length],
        ['interview', 'Mock interview', 'Talk through a job scenario. Get feedback when you end the interview.', roles.length]]
        .map(([id, title, hint, count]) => h('button', { key:id, disabled:busy || !count, 'aria-pressed':mode === id,
          onClick:() => onChoice({ mode:id }) }, h('strong', null, title), h('small', null, hint)))),
    interview ? h('label', { className:'topic' }, 'Role',
      h('select', { value:jobId, disabled:busy || roles.length === 1, onChange:e => onChoice({ mode, role:e.target.value }) },
        roles.map(job => h('option', { key:job.job_id, value:job.job_id }, job.company + ' · ' + job.title)))) :
      h('label', { className:'topic' }, 'Skill',
        h('select', { value:topic, disabled:busy, onChange:e => onChoice({ mode, skill:e.target.value }) },
          skillOptions(skills, overviewPlan))),
    demo || h('p', { className:'note' }, 'The AI coach receives your topic and recent messages',
      jobId && ', plus the job title and listed skills', '. Leave out personal details.'),
    alert,
    h('div', { className:'actions' }, h('button', { className:'primary', disabled:busy, onClick:() => send() },
      busy ? 'Starting…' : interview ? 'Start interview' : 'Start practice')));

  return h('section', { className:'job-card practice session', 'aria-label':'Learn and practice' },
    h('div', { className:'chat-title' },
      h('div', null, h('p', { className:'step' }, interview ? 'Mock interview' : 'Guided practice'), h('h2', null, topic)),
      !recap && h('button', { className:'text-button', disabled:busy || !history.length || Boolean(answer.trim()),
        title:answer.trim() ? 'Send or clear your draft first' : undefined, onClick:() => send({ finish:true }) },
        interview ? 'End interview' : 'Wrap up')),
    demo,
    h('div', { className:'conversation', role:'log', ref:chat, 'aria-label':'Conversation', tabIndex:0 },
      history.map((turn, i) => h(Exchange, { key:i, turn, speaker })),
      h(Exchange, { turn:{ ...reply, answer:pending?.message }, speaker }),
      busy && h('p', { className:'note', role:'status' }, pending.finish ? 'Preparing your recap…' : speaker + ' is typing…'),
      recap && h('div', { className:'recap' },
        h('h3', null, interview ? 'Interview feedback' : 'What you practiced'),
        h('p', null, messageText(recap.feedback)),
        recap.exercise && h(React.Fragment, null, h('h3', null, 'Try next'), h('p', null, messageText(recap.exercise))))),
    alert,
    recap ? h('div', { className:'actions' },
      !interview && h('button', { onClick:() => setRecap(null) }, 'Keep practicing'),
      h('button', { className:'primary', onClick:reset }, 'Practice again')) :
      h('form', { className:'composer', onSubmit:event => { event.preventDefault(); send(); } },
        h('textarea', { ref:input, 'aria-label':'Message', value:busy && !pending.finish && pending.message === answer.trim() ? '' : answer,
          rows:2, maxLength:1200, readOnly:busy, onChange:e => setAnswer(e.target.value),
          placeholder:interview ? 'Reply to the interviewer or ask for clarification…' : 'Try an answer or ask about anything that’s unclear…',
          onKeyDown:e => {
            if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) { e.preventDefault(); send(); }
          } }),
        h('div', { className:'chat-actions' },
          !interview && h(React.Fragment, null,
            h('button', { type:'button', disabled:busy, onClick:() => send({ shortcut:'Give me a hint.' }) }, 'Hint'),
            h('button', { type:'button', disabled:busy, onClick:() => send({ shortcut:'Show me an example.' }) }, 'Example')),
          !history.length && h('button', { className:'text-button', type:'button', onClick:reset, disabled:busy }, 'Back'),
          h('button', { className:'primary', type:'submit', disabled:busy || !answer.trim() }, 'Send'))));
}
function MatchesPage({ onBack, onFresh, reused, run, result, error, offline }) {
  const [tab, setTab] = useState('jobs');
  const [selectedId, setSelectedId] = useState(null);
  const [choice, setChoice] = useState({});
  const [checked, setChecked] = useState({});
  const checks = { values:checked, toggle:key => setChecked(old => ({ ...old, [key]:!old[key] })) };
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
  const selected = planReady && result.jobs.find(job => job.job_id === selectedId);
  const skills = planReady ? (selected || result).practice_skills || [] : [];
  const roles = planReady ? (selected ? [selected] : result.jobs).filter(job => job.title?.trim() && job.title.length <= 500) : [];
  const canPractice = planReady && Array.isArray(result.practice_skills) && (skills.length > 0 || roles.length > 0);
  const mode = !skills.length || (choice.mode === 'interview' && roles.length) ? 'interview' : 'learn';
  const role = roles.find(job => job.job_id === choice.role) || roles[0];
  const topic = mode === 'interview' ? role?.title : skills.includes(choice.skill) ? choice.skill : skills[0];
  const jobId = mode === 'interview' ? role?.job_id : selected?.job_id;
  const tabs = [['jobs', 'Jobs'], ['plan', planReady ? 'Plan' : 'Plan (after all jobs are checked)']];
  if (canPractice) tabs.push(['practice', 'Learn & practice']);
  if (resumeReady) tabs.push(['resume', 'Your resume']);
  const shown = planReady ? tab : 'jobs';
  const top = resumeReady && citedLines(result.resume)[0];
  function navigate(target, job = selected) {
    const id = job?.job_id ?? null;
    if (id !== selectedId) { setSelectedId(id); setChoice({}); }
    setTab(target);
    const button = document.getElementById('tab-' + target);
    if (button) window.requestAnimationFrame(() => {
      button.focus({ preventScroll:true });
      (document.querySelector('.job-focus') || button).scrollIntoView({ block:'nearest' });
    });
  }
  function practice(skill) {
    setChoice(skill ? { mode:'learn', skill } : { mode:'interview' });
    navigate('practice');
  }
  function moveTab(event) {
    const buttons = [...event.currentTarget.querySelectorAll('button:enabled')];
    const at = buttons.indexOf(event.target);
    const target = { ArrowRight:(at + 1) % buttons.length, ArrowLeft:(at + buttons.length - 1) % buttons.length,
      Home:0, End:buttons.length - 1 }[event.key];
    if (target == null) return;
    event.preventDefault();
    buttons[target].focus(); buttons[target].click();
  }
  return h('section', { className:'results-page' },
    h('button', { className:'text-button', onClick:onBack }, '← Back to preferences'),
    h('h1', null, 'Matches'),
    error && h('p', { role:'alert', className:'error' }, error),
    !error && !result && h('div', { className:'loading', role:'status' },
      h('p', null, stages[run?.stage] || 'Starting your match'),
      h('p', { className:'note' }, 'Candidates will appear after your resume is read.')),
    result && h(React.Fragment, null,
      reused && shown === 'jobs' && h('p', { className:'warning' },
        'Showing a saved result for this exact resume and preferences. ',
        h('button', { className:'text-button', onClick:onFresh }, 'Run fresh matching')),
      isPreliminary ? h('div', { className:'loading', role:'status' },
        h('strong', null, 'Preliminary candidates'),
        h('p', { className:'note' }, `${result.candidate_count} candidates found · Showing ${result.showing}. Detailed matching is running in the background; these are not recommendations yet.`),
        error && h('p', { className:'error' }, 'Detailed matching stopped. These candidates remain unverified.')) :
        shown === 'jobs' && h('p', { className:'note result-count' }, isPartial ?
          `${result.total_matched} of ${result.candidate_count} jobs checked · Showing ${result.showing}. Recommendations may change as more jobs finish.` :
          `${result.total_matched} jobs checked · Showing ${result.showing}`),
      shown === 'jobs' && !selected && top && top.jobs.size > 0 && h('p', { className:'headline' }, 'Your most-cited resume line: ',
        h('strong', null, `“${top.text}”`),
        ` The matcher cites it in ${top.jobs.size} of ${jobCount(result.resume.jobs.length)} checked. `,
        h('button', { className:'text-button', onClick:() => navigate('resume', null) }, 'See every line')),
      selected && h('div', { className:'job-focus' },
        h('div', { 'aria-live':'polite' }, h('strong', null, selected.title),
          h('span', null, selected.company, ' · ', actions[selected.action])),
        h('button', { onClick:() => navigate(shown, null) }, 'All jobs')),
      showTabs && h('div', { className:'tabs', role:'tablist', 'aria-label':'Match results', onKeyDown:moveTab },
        tabs.map(([id, label]) => h('button', { key:id, id:'tab-' + id, role:'tab', 'aria-selected':shown === id,
          tabIndex:shown === id ? 0 : -1, 'aria-controls':'panel-' + id, disabled:id === 'plan' && !planReady,
          onClick:() => setTab(id) }, label))),
      // Keep the panels mounted so switching tabs preserves checks, filters and practice answers.
      planReady && h('div', { id:'panel-plan', role:'tabpanel', 'aria-labelledby':'tab-plan', hidden:shown !== 'plan' },
        selected ? h(JobPlan, { key:selected.job_id, job:selected, checks, lines:result.resume?.lines,
          onResume:resumeReady && (() => navigate('resume')),
          onPractice:canPractice && practice, onInterview:canPractice && roles.length > 0 && (() => practice()) }) :
          h(PlanPanel, { plan:result.plan, offline, topics:skills, onPractice:practice, jobs:result.jobs, checks, lines:result.resume?.lines,
            onResume:resumeReady && (job => navigate('resume', job)) })),
      canPractice && h('div', { id:'panel-practice', role:'tabpanel', 'aria-labelledby':'tab-practice',
        hidden:shown !== 'practice' }, h(PracticePanel, { key:JSON.stringify([selectedId, mode, jobId, topic]),
          skills, overviewPlan:selected ? null : result.plan, roles, mode, topic, jobId,
          onChoice:next => setChoice({ ...choice, ...next }), runId:run?.run_id, offline })),
      resumeReady && h('div', { id:'panel-resume', role:'tabpanel', 'aria-labelledby':'tab-resume',
        hidden:shown !== 'resume' }, h(ResumePanel, { key:selectedId, resume:result.resume, offline, jobs:result.jobs, selected })),
      h('div', { id:'panel-jobs', role:showTabs ? 'tabpanel' : null, 'aria-labelledby':showTabs ? 'tab-jobs' : null,
        hidden:shown !== 'jobs' }, h(JobList, { result, levelNoteAbove, selected,
          onSelect:planReady && (job => navigate('plan', job)) }))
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
      page === 'matches' && h(MatchesPage, { key:run?.run_id, onBack:() => setPage('preferences'),
        onFresh:() => startMatching(true), reused, run, result, error, offline:mode === 'offline' })
    ),
    catalog && h('footer', { className:'catalog' },
      `Job catalog: ${catalog.job_count} jobs · ${catalog.release_id === 'legacy_baseline'
        ? 'development baseline' : `release ${catalog.release_id}`}`)
  );
}
ReactDOM.createRoot(document.getElementById('root')).render(h(App));
