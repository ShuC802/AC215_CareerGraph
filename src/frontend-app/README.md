# CareerGraph frontend demo

Run `npm start` with Node.js installed, then open http://127.0.0.1:5173.
No installation or build step is needed. React 18.3.1 is included locally.

## Flow
1. Upload one PDF/DOCX (up to 10 MB), or select the server-side synthetic sample resume.
2. Select one or more roles and experience levels.
3. Click **View matches**. After matching finishes, filter the displayed jobs by action.
4. Open **Plan** for resume edits by job and common priorities across jobs within reach. Select a job card or **View plan** for that posting's checklist. The selected job stays in effect across Plan, Learn & practice and Your resume. Select **All jobs** to return to the overview.
5. Open **Learn & practice**. **Guided practice** asks about a named skill. If the plan names none, the picker uses skills from the postings. **Mock interview** asks about a role at a specific employer. Both modes ask three questions and suggest an exercise. Offline mode uses fixed prompts and self-review.
6. Open **Your resume** to check suggested edits against the original bullets. The overview counts jobs that cite each bullet for a requirement you meet. A partial match alone does not add to that count.

Switching tabs preserves filters, checked items and draft answers. Changing jobs or practice topics starts a new practice session. Starting a new match or leaving the results resets all three.
Back navigation preserves selections in memory. Refresh resets them.
The sample control asks the API to use its saved synthetic resume. A real file is uploaded to the local API and saved under ignored `runtime/runs/`. Start the FastAPI service described in the root README before clicking View matches.

## Code
- app.js: ResumeStep, Choices, PreferencesStep, MatchesPage, and App.
- styles.css: minimal responsive styling.
- server.mjs: local static file server.
- app.test.mjs: unit tests for the components. Run `node --test app.test.mjs` (needs Node.js, no install).
- vendor/: React, ReactDOM, and their MIT license.

`app.js` sends the file and independent preferences to `POST /runs`, polls `GET /runs/{id}`, and reads `GET /runs/{id}/result`. Page navigation still uses React state rather than a router. Returning to preferences keeps the selected values in memory.
