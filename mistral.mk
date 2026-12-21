# From a pinned DwarfStar checkout, make -f Makefile -f ../mistral.mk ...
PILOT_DIR := $(dir $(lastword $(MAKEFILE_LIST)))
mistral-score.o: $(PILOT_DIR)mistral_score.c ds4.h
	$(CC) -I. -std=c99 -Wall -Wextra -O2 -c -o $@ $<

mistral-score: mistral-score.o $(CORE_OBJS)
	$(DS4_LINK) -o $@ $^ $(DS4_LINK_LIBS)
