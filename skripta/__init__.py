"""Skripta.

Personal handwriting synthesis around Emuru (CVPR 2025): fine-tuning pipeline,
250 DPI page layout with math and annotation markup, physical ink compositing,
scanner simulation, a desktop studio and an MCP server.

Importing the package is cheap: heavy ML dependencies (torch, transformers,
diffusers) are only imported by the modules that need them.
"""

__version__ = "0.1.0"

__all__ = ["__version__"]
