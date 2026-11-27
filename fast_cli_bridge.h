#ifndef FAST_CLI_BRIDGE_H
#define FAST_CLI_BRIDGE_H

#include <stdio.h>
#include "sequences.h"
#include "lastz.h"

FILE *fast_lastz_open_seq_stream(const char *filename);

int  fast_lastz_cli_can_accelerate(const control *p, const seq *target, const seq *query, int has_debug_or_stats);
void fast_lastz_cli_build_target(seq *target, control *p);
int  fast_lastz_cli_is_active(void);
void fast_lastz_cli_search_strand(seq *target, seq *query, control *p, void *hitProcInfo);
void fast_lastz_cli_cleanup(void);

#endif // FAST_CLI_BRIDGE_H
