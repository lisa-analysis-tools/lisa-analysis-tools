# Security

<!-- When "Private vulnerability reporting" is switched on in the repository's settings, the first
way is: "use 'Report a vulnerability' on the Security tab", and the address is the second. -->

## Reporting a problem

If you find something that could harm people who install or run this software, do not open a
public issue. Write to <mikekatz04@gmail.com>.

Say what you found, which package and version, and how to reproduce it. We aim to answer
within five working days. We will tell you what we plan to do and credit you if you wish.

## Which versions get fixes

The latest release of each package, and the `dev` branch.

## Things to know

- **The package is called `lisaanalysistools`.** `lisatools` on PyPI is an unrelated project.
- **Open run files only from people you trust.** Parts of the global fit save and load Python
  pickle files, and loading a pickle can run any code it contains.
