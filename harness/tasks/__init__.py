"""Scripted task plans for the FP-Agent honey-site tasks (same instructions as FP-Agent's prompts).

Each task: START path (relative to the version prefix), TASK_NAME (as in FP-Agent's `source.task_name`)
and run(driver) that performs the task with human-like actions only (no DOM writes, no element.click()).
"""
from . import forums, shop

TASKS = {"shop": shop, "forums": forums}
