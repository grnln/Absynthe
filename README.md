# Absynthe — Synthetic Graph Dataset Framework
This is an extension of the Absynthe [^absynthe] dataset generation tool that implements multiple strategies for searching for perturbation chains on the generated graphs.

## Installation
The tool requires Python 3.14 or newer, and creating a virtual environment is recommended:

```bash
python -m venv .venv
```

Afterwards, the virtual environment shall be activated:

- On Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

- On Linux/macOS:

```bash
source .venv/bin/activate
```

Finally, the tool's dependencies shall be installed:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -r requirements-web.txt
```

## Generating Datasets with Perturbation Chains
In order to generate the pre-configured datasets that include perturbation chains, the following commands should be executed:

- To generate the dataset for the "strict" validity criterion:

```bash
python scripts/gen_dataset.py configs/chain_base.json
```

- To generate the dataset for the "loose" validity criterion:

```bash
python scripts/gen_dataset.py configs/chain_new_changed_elements.json
```

This extension was developed alongside a paper submitted to the Research Track of the 2027 European Semantic Web Conference. Please note that, in said paper, the validity criteria have undergone a naming change (the "base" criterion becomes the "strict" criterion and the "new changed elements" criterion becomes the "loose" criterion). Furthermore, the code and datasets contain data associated with a heuristic that is not considered in the paper due to it not being properly testable under our configuration (the "connected components" heuristic).

## License
This repository is licensed under the GNU General Public License v3.0 (GPL-3.0). See the [GPL-3.0 license](GPL-3.0%20license) file in the project root for the full text.

[^absynthe]: Calderón, J., Ayala, D., Hernández, I., Ruiz, D. (2026). Graphtender: An Interactive Generator of Absence-Aware Synthetic Graph Datasets. In: Posenato, R., Vanderfeesten, I. (eds) Advanced Information Systems Engineering Workshops. CAiSE 2026. Lecture Notes in Business Information Processing, vol 586. Springer, Cham. https://doi.org/10.1007/978-3-032-28160-9_3