# CareerGraph frontend demo

Run `npm start` with Node.js installed, then open http://127.0.0.1:5173.
No installation or build step is needed. React 18.3.1 is included locally.

## Flow
1. Upload one PDF/DOCX (up to 10 MB), or select the server-side synthetic sample resume.
2. Select one or more roles and experience levels.
3. Click **View matches**. After matching finishes, filter the displayed jobs by action.
4. Use **Plan** to check off next steps. Each item separates required skills, preferences and responsibilities.
5. Choose **Practice** beside a skill in **Plan** or open **Learn & practice** to choose a skill or matched job title. If the plan names no skills, the coach offers skills listed in your matched postings. Guided practice and mock interviews each ask three questions. The online coach uses your answers for follow-ups and suggests a final exercise. Offline mode offers fixed prompts and self-review.
6. Use **Your resume** to see which checked jobs cite each bullet.

Switching tabs preserves filters, checked items and draft answers. Starting a new match or leaving the results resets them. A new practice topic starts a new session.
Back navigation preserves selections in memory. Refresh resets them.
The sample control asks the API to use its saved synthetic resume. A real file is uploaded to the local API and saved under ignored `runtime/runs/`. Start the FastAPI service described in the root README before clicking View matches.

## Code
- app.js: ResumeStep, Choices, PreferencesStep, MatchesPage, and App.
- styles.css: minimal responsive styling.
- server.mjs: local static file server.
- app.test.mjs: unit tests for the components. Run `node --test app.test.mjs` (needs Node.js, no install).
- vendor/: React, ReactDOM, and their MIT license.

`app.js` sends the file and independent preferences to `POST /runs`, polls `GET /runs/{id}`, and reads `GET /runs/{id}/result`. Page navigation still uses React state rather than a router. Returning to preferences keeps the selected values in memory.
