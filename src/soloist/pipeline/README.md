# pipeline: a run, from the inlist to the summary

This folder decides what is run, on which stars, and whether a stored result is still valid. It contains no astrophysics.

| file | does | start reading at |
|---|---|---|
| `driver.py` | goes through the stages in batches of stars, publishes a batch once it is complete, writes `run_info.json` | `run` |
| `stages.py` | the list of stages with the function of each (`RUN`), and the process that a stage is started in | `RUN`, `execute` |
| `project.py` | what a run is to do: paths, target table with the starting values, stages, and the checks before the start | `resolve`, `plan` |
| `provenance.py` | what every result depends on: settings, versions, inputs. `resume` compares these records | `dependencies`, `settings`, `Index` |
| `rows.py` | reads and writes the tables without changing a digit | |
| `summary.py` | joins the tables of all stages into `summary.csv` and gives each star a verdict, which also decides what is sampled | `collect`, `verdict` |

A stage is a function `run(cfg, folder, targets)`. To add one: write the function, list it in `RUN`, name its files in
`soloist/folder.py` and give it a section in `soloist/config.py`.
