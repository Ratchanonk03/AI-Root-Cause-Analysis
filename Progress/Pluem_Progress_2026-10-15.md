# Progress Report

- **Student name:** Ratchanon Khongsawi
- **Nickname:** Pluem
- **Date range:** 2026-10-02 to 2026-10-15

## Activities and accomplishments

- Added tool-call middleware that limits argument and output size.
- Moved the LLM package out of the graph package and reorganized the tests.
- Added an Azure adapter and switched the agents to use it.
- Added a git-repository evidence source for code evidence.
- Updated the evaluation scorers and the code inspector prompt.

## Problems and issues

- Tool outputs could become too large for the model, and the agent sometimes repeated identical tool calls. The new middleware limits both.
