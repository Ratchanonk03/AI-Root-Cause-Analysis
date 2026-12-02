# Progress Report

- **Student name:** Ratchanon Khongsawi
- **Nickname:** Pluem
- **Date range:** 2026-08-01 to 2026-08-20

## Activities and accomplishments

- Replaced the multi-worker prototype with a single-agent core (v0.2.0) and produced the first end-to-end root cause analysis (v0.3.0).
- Upgraded the investigation from a fixed model workflow to an agent that chooses and calls tools.
- Added image tools so the agent can inspect failure screenshots.
- Restructured and refactored the project and added unit tests.
- Planned the next features: work-item evidence from Azure DevOps, a second evaluation dataset, and a RAG pipeline.

## Problems and issues

- The Ranorex report alone does not contain enough information to find the root cause, so the agent needs external evidence sources.
