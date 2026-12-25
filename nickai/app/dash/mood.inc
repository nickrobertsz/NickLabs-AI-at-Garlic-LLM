inline int mood(const Dash& d) {
    if (d.problem != "") {
        return 3;
    }
    if (d.soc_c >= 85) {
        return 2;
    }
    if (d.phase == 3) {
        return 1;
    }
    return 0;
}
