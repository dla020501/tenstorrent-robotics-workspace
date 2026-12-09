"""Use the verified exact-C world while completing its runtime metadata view.

Physics, traces, constraints, reset and storage selection are inherited verbatim.
The old compact contract predates the common metadata contact_slots field.
"""
from .mujoco_nativeccd_ground_world import MujocoNativeCCDGroundWorld as VerifiedGroundWorld


class MujocoNativeCCDRuntimeWorld(VerifiedGroundWorld):
    def runtime_metadata(self):
        contract=self.compact.contract
        if 'contact_slots' in contract:return super().runtime_metadata()
        count=len(contract['indices'])
        if count*3+contract['limit_rows']!=contract['constraint_rows']:
            raise ValueError('Metadata contact count must match actual selected physical rows')
        self.compact.contract={**contract,'contact_slots':count}
        try:return super().runtime_metadata()
        finally:self.compact.contract=contract
