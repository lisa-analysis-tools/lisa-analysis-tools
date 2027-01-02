# Governance

> **Draft for comment. Nothing on this page is in force, and no role has a holder yet.**
> To comment, open an issue in
> [lisa-analysis-tools](https://github.com/lisa-analysis-tools/lisa-analysis-tools/issues).
> Comments are open for four weeks after the first beta of 2.0.

This page says who may do what, how decisions are made, and how someone takes on or leaves
a role. It covers lisatools (installed as `lisaanalysistools`), Eryn, GBGPU,
GPUBackendTools, BBHx and the LATW tutorials. FastEMRIWaveforms is a separate project with
its own maintainers.

## Roles

| Role | What it is | May | Is asked to |
|---|---|---|---|
| **Contributor** | anyone who opens an issue or a pull request | propose any change | follow the [contributing guide](CONTRIBUTING.md) |
| **Triage** (optional) | someone who helps regularly | label and close issues, ask for changes | keep the list of open issues tidy |
| **Scientific developer** | looks after one science area, see below | review and merge changes in that area | give a first response within five working days; keep the area's tests passing |
| **Core developer** | looks after the global-fit engine, the stored state and output file, the compiled code, the build and the releases | review and merge changes in those parts | the same, and carry out releases |
| **Steering council** | three to five people; no employer holds more than half of the seats | decide on structure and shared interfaces; appoint and remove scientific and core developers; approve releases | write design notes; settle disagreements; handle conduct reports passed on to it |
| **Project lead** | one council member, for a term with an end date | speak for the project; one vote, like every council member | keep the council's work moving |

With three or five seats, the rule on employers means at least three institutions.

**Science areas:** galactic binaries; massive black hole binaries; EMRIs; stellar-origin
binaries; noise and sensitivity; signal domains and transforms; documentation; tutorials.
An area can have more than one scientific developer, a person can look after more than one area,
and a scientific developer can be a core developer as well. Below, *developer* means someone who
holds one of these two roles.

Holders and their areas will be listed in `AUTHORS.md` once people have agreed.

## How decisions are made

**Everyday changes.** A pull request, approved by one scientific developer of the area who is not its
author.

**Changes to something other code relies on.** This means the global-fit state and output
file today, and the written plug-in interface once it exists. Two approvals, one of them
from a core developer.

**Larger decisions.** Someone writes a design note: a page or two saying what, why, and what
else was considered. It is open for comment for seven days. If nobody objects, it is
accepted. An objection needs a reason. If it cannot be settled by talking, the council
votes. More than half of the council must be in favor; otherwise things stay as they are.

Decisions are written down in the repository, including the ones that were turned down.

## Becoming a scientific or core developer

1. Any developer can nominate someone, including someone from outside their own group.
2. What counts is good judgment in the area, shown by pull requests, reviews, physics
   checks, documentation or help given to others. Writing a lot of code is not required.
3. The council confirms the nomination, and the person accepts the duties in the table.

## Stepping down

- A developer can step down at any time by telling the council.
- After twelve months without activity, a developer moves to emeritus status, with thanks.
  They can ask to come back.
- The council can remove a developer who does not carry out the duties after being asked,
  or who breaks the [code of conduct](CODE_OF_CONDUCT.md). They are told why first, and can
  reply.

## Releases

A release is made when it is ready. There is no fixed schedule. One person is release
manager for each release, and the task rotates. The steps are in [RELEASING.md](RELEASING.md).
Version 1.2 receives fixes until 2.0 is final.

## Accounts

The GitHub organization and each package on PyPI have at least two owners, from different
institutions.

## Credit

- Everybody who contributed to a package is an author of the software: in its citation file, on
  Zenodo and on PyPI. `AUTHORS.md` lists them in three groups: core developers, scientific
  developers, contributors. Who has held a role stays in that group.
- The documentation names the authors of each part.
- We propose a software paper for 2.0. Its authors would be the core and scientific developers,
  current and former, who agree to be on it. The contributors are named in the acknowledgements.

## Conduct

Reports go to the contact named in the [code of conduct](CODE_OF_CONDUCT.md). The aim is a contact
who is not the project lead. Until somebody has agreed, it is the lead.

## Getting started

Until an area has two people who can review, its changes cannot all be approved by someone
other than the author. The approval rules apply to each area from the day it has a second
reviewer.

## Questions for you

1. Are these the right areas? Is yours missing?
2. How long should the lead's term be? One option is that the first term ends when 2.0 is
   final.
3. How should council members be chosen after the first council?
4. Is seven days long enough to comment on a design note?
5. Would you, or someone you know, like to look after an area? What would make that possible?
