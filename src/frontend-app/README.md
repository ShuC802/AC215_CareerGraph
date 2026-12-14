# CareerGraph frontend demo

Run `npm start` with Node.js installed, then open http://127.0.0.1:5173.
No installation or build step is needed. React 18.3.1 is included locally.

## Flow
1. Upload one PDF/DOCX (up to 10 MB), or select the server-side synthetic sample resume.
2. Select one or more roles and experience levels.
3. Click **View matches**. After matching finishes, filter the displayed jobs by action.
4. Open **Plan** for resume edits by job and common priorities across jobs within reach. Select a job card or **View plan** for that posting's checklist. The selected job stays in effect across Plan, Learn & practice and Your resume. Select **All jobs** to return to the overview.
5. Open **Learn & practice**. For **Guided practice**, pick a skill and ask the tutor questions at your own pace. Use **Hint** or **Example** for help. **Wrap up** gives a recap, and **Keep practicing** returns to the same lesson. For **Mock interview**, choose a posting and respond to the interviewer. Select **End interview** for feedback. Offline mode uses preset prompts and self-review.
6. Open **Your resume** to review suggested edits. Expand **Details** to check the supporting quotes. The overview counts jobs that cite each bullet for a requirement you meet. A partial match alone does not add to that count.

Press Enter to send a message or Shift+Enter for a new line. The browser keeps a separate conversation for each job, mode and topic and sends the ten most recent exchanges with each request. Return to a job to resume the conversation or retry a failed answer. Switching tabs preserves filters, checked items and drafts. Leaving the results or starting a new search clears them.
Back navigation preserves selections in memory. Refresh resets them.
The sample control asks the API to use its saved synthetic resume. A real file is uploaded to the local API and saved under ignored `runtime/runs/`. Start the FastAPI service described in the root README before clicking View matches.

## Code
- app.js: ResumeStep, Choices, PreferencesStep, MatchesPage, and App.
- styles.css: minimal responsive styling.
- server.mjs: local static file server.
- app.test.mjs: unit tests for the components. Run `node --test app.test.mjs` (needs Node.js, no install).
- vendor/: React, ReactDOM, and their MIT license.

`app.js` sends the file and independent preferences to `POST /runs`, polls `GET /runs/{id}`, and reads `GET /runs/{id}/result`. Page navigation still uses React state rather than a router. Returning to preferences keeps the selected values in memory.
