"""Blackhole SFPU prismatic integrator: state stays in registers within a chunk."""
from pathlib import Path
import struct
import time

from .coupled_device import PrismaticPhysics


def float_bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


class FusedPrismatic(PrismaticPhysics):
    def __init__(self, config, position, velocity, anchors):
        super().__init__(config, position, velocity, anchors)
        self.programs = {}
        self.physics_steps = self.program_calls = 0
        started = time.perf_counter()
        try:
            if self.mesh.arch() != self.tt.Arch.BLACKHOLE:
                raise ValueError("Fused prismatic kernel currently supports Blackhole only")
            saved = {key:self.tt.clone(self.state[key]) for key in ("q","w","x")}
            try:
                for count in sorted({1, config.trace_batch}):
                    program = self._program(count)
                    self.tt.generic_op(self.io, program)
                    self.programs[count] = program
                for key, value in saved.items():
                    self.tt.copy(value,self.state[key])
                self.tt.synchronize_device(self.mesh)
            finally:
                for value in saved.values():
                    self.tt.deallocate(value)
        except BaseException:
            self.close()
            raise
        self.prepare_seconds = time.perf_counter()-started

    def _program(self, steps):
        tt, c = self.tt, self.config
        tiles = self.shape[0]*self.shape[1]//1024
        grid = self.mesh.compute_with_storage_grid_size()
        coords = [tt.CoreCoord(i%grid.x, i//grid.x) for i in range(tiles)]
        cores = tt.CoreRangeSet([tt.CoreRange(core, core) for core in coords])
        state = self.state
        inputs = [state[k] for k in ("q", "w", "ax")]
        outputs = [state[k] for k in ("q", "w", "x")]
        self.io = [*inputs, state["x"]]
        reader_args, writer_args = tt.RuntimeArgs(), tt.RuntimeArgs()
        for tile, core in enumerate(coords):
            reader_args[core.x][core.y] = [*[t.buffer_address() for t in inputs], tile]
            writer_args[core.x][core.y] = [*[t.buffer_address() for t in outputs], tile]
        def accessors(tensors):
            return [arg for tensor in tensors for arg in tt.TensorAccessorArgs(tensor).get_compile_time_args()]
        source = Path(__file__).resolve().parent/"kernels"
        compute_config = tt.ComputeConfigDescriptor(fp32_dest_acc_en=True,math_approx_mode=False)
        # Blackhole's configuration table contains 64 circular-buffer slots;
        # the three FP32 inputs must bypass the lower-precision SrcA copy path.
        compute_config.unpack_to_dest_mode = [tt.UnpackToDestMode.UnpackToDestFp32]*3+[tt.UnpackToDestMode.Default]*61
        kernels = [tt.KernelDescriptor(kernel_source=str(source/"prismatic_reader.cpp"),
                                      core_ranges=cores, compile_time_args=accessors(inputs),
                                      runtime_args=reader_args, config=tt.ReaderConfigDescriptor()),
                   tt.KernelDescriptor(kernel_source=str(source/"prismatic_writer.cpp"),
                                      core_ranges=cores, compile_time_args=accessors(outputs),
                                      runtime_args=writer_args, config=tt.WriterConfigDescriptor()),
                   tt.KernelDescriptor(kernel_source=str(source/"prismatic_compute.cpp"),
                                      core_ranges=cores,
                                      compile_time_args=[*[float_bits(v) for v in
                                          (-c.joint_stiffness,c.joint_damping,c.joint_force,
                                           c.dt/c.joint_mass,c.dt,c.joint_limit)],steps],
                                      config=compute_config)]
        buffers = [tt.CBDescriptor(total_size=4096,core_ranges=cores,
                                  format_descriptors=[tt.CBFormatDescriptor(buffer_index=index,
                                      data_format=tt.float32,page_size=4096)])
                   for index in (0,1,2,16,17,18)]
        return tt.ProgramDescriptor(kernels=kernels,cbs=buffers,semaphores=[])

    def step(self):
        self.step_many(1)

    def step_many(self, steps):
        if steps < 1:
            raise ValueError("Positive step count required")
        blocks, remainder = divmod(steps,self.config.trace_batch)
        for count, repeats in ((self.config.trace_batch,blocks),(1,remainder)):
            for _ in range(repeats):
                self.tt.generic_op(self.io,self.programs[count])
                self.program_calls += 1
        self.physics_steps += steps

    def metadata(self):
        return {**super().metadata(),"execution_mode":"fused", "physics_steps":self.physics_steps,
                "operation_calls":19*self.physics_steps,
                "operations":{"equivalent_prismatic_math":19*self.physics_steps},
                "operation_count_basis":"equivalent eager math operations; actual launches in device_program_calls",
                "host_compute_dispatch_calls":self.program_calls, "prepare_seconds":self.prepare_seconds,
                "fused_batch":self.config.trace_batch, "device_program_calls":self.program_calls,
                "active_compute_cores":self.shape[0]*self.shape[1]//1024,
                "state_buffers":"fixed addresses; q/w updated in place on device",
                "intermediate_state":"SFPU registers within each chunk"}
