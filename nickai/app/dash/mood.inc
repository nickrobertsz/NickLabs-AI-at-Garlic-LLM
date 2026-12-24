inline int mood(const Dash& d) { return !d.problem.empty() ? 3 : d.soc_c >= 85 ? 2 : d.phase == 3 ? 1 : 0; }
