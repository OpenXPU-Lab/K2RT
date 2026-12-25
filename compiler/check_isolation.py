# SPDX-License-Identifier: Apache-2.0
"""Exercise production compilation with historical experiments and research disabled."""
from pathlib import Path
import sys
import unittest


class Boundary:
    def __init__(self, forbidden):
        self.forbidden = forbidden
        self.attempts = []

    def find_spec(self, fullname, path=None, target=None):
        if fullname.partition('.')[0] in self.forbidden:
            self.attempts.append(fullname)
            raise ImportError('forbidden dependency: '+fullname)


def run():
    if not sys.flags.isolated or not sys.flags.dont_write_bytecode:
        raise ValueError('use a fresh python -IB process')
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    policy = Boundary({'examples','search'})
    sys.meta_path.insert(0,policy)
    # The fixed owner is built from the compiler distribution. The resident
    # client uses the native ABI even when the host test double is absent.
    from compiler.v01 import fixed
    from backends.kl1.v04 import resident_reopen
    from runtime import native
    owner = Path(fixed.__file__).resolve().with_name("fixed_owner.c")
    if fixed.OWNER != owner or not owner.is_file() or b'examples/' in owner.read_bytes():
        raise ValueError("expected the compiler's CPU owner source")
    if any(getattr(resident_reopen, name) is not getattr(native, name)
           for name in ("Arg", "Grant", "Image", "Report")):
        raise ValueError("resident client uses a different native ABI")
    # test_registry compiles a real mixed Program. The separate legacy test_program
    # also imports the networks12 reference application and runs in integration.
    suites = ['compiler.test_registry','compiler.test_dispatch','compiler.test_kl1_dense',
              'compiler.v04.test_dataflow','compiler.v04.attention20_test',
              'backends.kl1.v04.test_stage_mlp35','compiler.placement.test_capacity',
              # Other mixed35 tests load example archives as test inputs.
              'compiler.platform.test_mixed35.MixedGraphTests.'
              'test_existing_attention_portfolio_binds_request_images_and_operation']
    result = unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromNames(suites))
    if not result.wasSuccessful() or policy.attempts or policy.forbidden.intersection(sys.modules):
        raise ValueError(('unexpected compile dependency or failure',policy.attempts))
    # The opposite direction is intentional. Research can use the Compiler,
    # but the portable research primitives must not need historical modules.
    policy.forbidden.remove('search')
    from search import groups, matrix, stack, placement, routes
    from compiler import kl1_group_search, kl1_matrix_search, kl1_stack_search
    from compiler import kl1_route_placement, kl1_route_search
    for old,new,fn in ((kl1_group_search,groups,'frontier'),(kl1_matrix_search,matrix,'propose'),
                       (kl1_stack_search,stack,'collect'),(kl1_route_placement,placement,'cold'),
                       (kl1_route_search,routes,'inventory')):
        if getattr(old,fn) is not getattr(new,fn):
            raise ValueError('duplicate implementation: '+fn)
    if policy.attempts or 'examples' in sys.modules:
        raise ValueError('experimental dependency: '+str(policy.attempts))
    print('PASS isolated lowering and five offline compatibility paths')


if __name__=='__main__':
    run()
