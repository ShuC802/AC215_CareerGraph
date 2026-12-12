# CareerGraph frontend demo

Run `npm start` with Node.js installed, then open http://127.0.0.1:5173.
No installation or build step is needed. React 18.3.1 is included locally.

## Flow
1. Upload one PDF/DOCX (up to 10 MB), or select the server-side synthetic sample resume.
2. Select one or more roles and experience levels.
3. Click View matches to start a backend run and open the Matches page. The page polls for completion and shows up to eight recommendation cards on the Jobs tab; the plan across jobs is on the Plan tab, which opens when matching is complete. Long parts start closed and open on click: the notes and the "Related skills (experimental)" line on a card (with the model's validation scores), and the job names under each plan item. A plan item also says which jobs would get another action if the resume fully showed it, when the API gives that (whole requirement sentences only). A level note that applies to every card is shown once above the cards. The Your resume tab (also when matching is complete) lists each resume line with one square per checked job, filled when the matcher cites the line for a requirement of that job; the most-cited line is named above the tabs, and the requirements under a line start closed.

Back navigation preserves selections in memory. Refresh resets them.
The sample control asks the API to use its saved synthetic resume. A real file is uploaded to the local API and saved under ignored `runtime/runs/`. Start the FastAPI service described in the root README before clicking View matches.

## Code
- app.js: ResumeStep, Choices, PreferencesStep, MatchesPage, and App.
- styles.css: minimal responsive styling.
- server.mjs: local static file server.
- app.test.mjs: unit tests for the components. Run `node --test app.test.mjs` (needs Node.js, no install).
- vendor/: React, ReactDOM, and their MIT license.

`app.js` sends the file and independent preferences to `POST /runs`, polls `GET /runs/{id}`, and reads `GET /runs/{id}/result`. Page navigation still uses React state rather than a router. Returning to preferences keeps the selected values in memory.
