# Gemini Program Creation Rules

This document outlines the rules and guidelines for creating programs with the assistance of the Gemini CLI.

## 1. Product Requirements Document (PRD) First

Before any implementation begins, a Product Requirements Document (PRD) must be created. The PRD will define the scope, features, and goals of the project. **User approval of the PRD is mandatory before proceeding to the implementation phase.**

## 2. Comprehensive README

The primary deliverable of any project is not just the code, but a comprehensive and well-documented `README.md` file. The `README.md` should serve as a complete guide to the project, enabling anyone who reads it to understand the project's purpose, methodology, and results.

The README must include, but is not limited to, the following sections where applicable:

*   **Introduction:** A clear and concise overview of the project's purpose.
*   **Installation and Setup:** Detailed instructions on how to set up the environment and run the program.
*   **Usage:** Clear examples of how to use the program.
*   **Data Analysis:** If the project involves statistical data, the README must include:
    *   Graphs visualizing the data.
    *   A thorough analysis and interpretation of the data and graphs.
*   **Machine Learning Models:** If the project involves machine learning, the README must include:
    *   A detailed explanation of the model(s) used.
    *   A confusion matrix to evaluate model performance.
    *   Error measurement and analysis, including graphs to visualize error rates.
*   **Results:** A summary of the project's findings and outcomes.

## 3. Python Environment

*   **Virtual Environment:** All Python code must be executed within a virtual environment managed by `uv`.
*   **Dependencies:** A `requirements.txt` file must be included and populated with all necessary project dependencies. Even if a `pyproject.toml` file is used for project configuration, a `requirements.txt` must also be provided for clear and explicit dependency management. The `README.md` should contain instructions on how to install dependencies using `uv pip install -r requirements.txt`.

## 4. Code Quality and Constraints

*   **Bytecode Compilation and Validation:** For improved loading performance, all Python `.py` files must be compiled into optimized bytecode (`.pyc` files) using `python -m compileall .` before deployment or significant execution. This step also serves as a syntax validation check. While this provides minor startup performance benefits, for critical performance-intensive sections, specialized libraries (e.g., NumPy for numerical operations, Numba for JIT compilation) or external tools like Cython should be considered and justified in the PRD.
*   **File Length:** Each Python file must not exceed a maximum of 150 lines of code. This is to encourage modular, readable, and maintainable code.