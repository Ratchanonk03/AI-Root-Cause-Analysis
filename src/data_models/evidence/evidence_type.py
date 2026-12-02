from typing import Literal, TypeAlias

EvidenceType: TypeAlias = Literal[
    "log_message",
    "stacktrace",
    "metadata",
    "code_snippet",
    "file",
    "file_content",
    "image_file",  # NEED TO CHECK THE LOGIC AND PROMPT
    "image_observation",
    "azure_dev_ops_work",
    "azure_dev_ops_wiki",
]
