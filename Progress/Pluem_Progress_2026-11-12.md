# Progress Report

- **Student name:** Ratchanon Khongsawi
- **Nickname:** Pluem
- **Date range:** 2026-10-30 to 2026-11-12

## Activities and accomplishments

- Profiled the investigation run time per failed test case (about 10 minutes) and found that the Azure DevOps inspector agent takes the longest.
- Added a query builder and timing utilities to profile each step.
- The agent now lists in-scope work items before calling the Azure DevOps inspector, uses a dynamic prompt, and treats each inspector as optional.
- Added scope filtering so the agent only uses work items and code for the application version under test, not outdated versions.
- The code inspector now takes its settings from the application config.
- Built an evaluation dataset from the test reports of internal application A.
- Fixed an infinite-loop bug in the investigation agent.
- Planned evaluation datasets for internal applications B and C.

## Problems and issues

- Run time could not yet be reduced significantly; the Azure DevOps inspector remains the bottleneck.
- Test results for internal application B could not be retrieved, which blocks building its dataset.
