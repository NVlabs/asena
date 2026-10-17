"""Offline evaluation of the flight recorder's bags.

Every REC press becomes an eval episode: one streaming pass over the bag
fans messages out to small independent extractors, producing a per-bag
metrics JSON (for trends) and a Markdown report (for humans).
"""
