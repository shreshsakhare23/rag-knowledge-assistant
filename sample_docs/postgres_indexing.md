# PostgreSQL Indexing Guide

B-tree indexes accelerate equality and range predicates on ordered column types such as integers, timestamps, and text.

For composite indexes, place equality filter columns before range predicates to maximize index selectivity.

Use `EXPLAIN (ANALYZE, BUFFERS)` to verify whether the query planner chooses an index scan or sequential scan and to spot unexpected disk reads.
