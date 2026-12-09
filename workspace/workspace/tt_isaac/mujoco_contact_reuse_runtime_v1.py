"""Reuse routing selection only within a single unmodified compact solve."""
def install(solver):
    original_solve = solver.solve
    original_routing = solver.routing
    original_arguments = solver.compact.arguments
    state = dict(active=False, pending=None, reused=0, recomputed=0)

    def routing(values, force_full=None):
        state['pending'] = None
        mask = original_routing(values, force_full)
        if state['active'] and not any(mask):
            state['pending'] = tuple(values[4:])
        return mask

    def arguments(values):
        pending = state['pending']
        state['pending'] = None
        if (state['active'] and pending is not None
                and len(pending) == len(values[4:])
                and all(a is b for a, b in zip(pending, values[4:]))):
            state['reused'] += 1
            contacts = solver.compact.contacts
            return [*values[:4], *contacts.outputs, contacts.count]
        state['recomputed'] += 1
        return original_arguments(values)

    def solve(values, core, force_full=None):
        if state['active']:
            raise RuntimeError('Contact reuse does not support reentrant solves')
        state.update(active=True, pending=None)
        try:
            return original_solve(values, core, force_full)
        finally:
            state.update(active=False, pending=None)

    solver.routing = routing
    solver.compact.arguments = arguments
    solver.solve = solve
    return state
