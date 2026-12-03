"""Task 115 demonstration requirements entry point."""

from src.evaluation.demonstration_requirements import (
    build_task115_requirements,
    resolve_supported_query,
    resolve_question_to_retrieval_inputs,
    write_task115_requirements,
)

__all__ = [
    "build_task115_requirements",
    "resolve_supported_query",
    "resolve_question_to_retrieval_inputs",
    "write_task115_requirements",
]


if __name__ == "__main__":
    from src.evaluation.demonstration_requirements import main

    main()
