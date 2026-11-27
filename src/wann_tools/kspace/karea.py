from typing import Any

import numpy as np

from wann_tools.kspace.base import KSpaceProvider

from .space_groups import Space_Groups


class KArea(KSpaceProvider):

   def __init__(
      self,
      bvec,
      group: str,
      n1: int,
      n2: int,
      level: float,
      fixed_axis: int,
      centre: str | None,
      width: float | None,
   ):

      # inherited properties
      self._bvec = bvec
      if group in Space_Groups: # Validate Space group
         self._group = Space_Groups[group]
      else:
         raise ValueError(f"Space group {group} not in the database")


      self.nk1 = n1
      self.nk2 = n2
      self.nkps = self.nk1 * self.nk2

      if width is None: # TODO this only works for 160
         self.width = 2 * np.linalg.norm(self._bvec[:,0]) * 4.0/3.0
      else:
         self.width = width

      t1 = np.linspace(-0.5, 0.5, self.nk1)
      t2 = np.linspace(-0.5, 0.5, self.nk2)

      frac_1, frac_2 = np.meshgrid(t1,t2,indexing='xy')
      frac_fixed = np.ones_like(frac_1) * level

      if fixed_axis == 0:
         frac = np.dstack((frac_fixed, frac_1, frac_2))
      elif fixed_axis == 1:
         frac = np.dstack((frac_1, frac_fixed, frac_2))
      elif fixed_axis == 2:
         frac = np.dstack((frac_1, frac_2, frac_fixed))
      else:
         raise Exception(f"axis {fixed_axis} not valid")


      if centre is None:
         k = np.einsum('ji, xyj -> xyi', bvec, frac, optimize=True)
      elif centre in self.space_group:
         k = np.einsum(
            'ji, j -> i',
            bvec,
            Space_Groups['160'][centre],
            optimize=True,
         ) + frac * self.width
      else:
         raise ValueError

      self._k = k

   @property
   def count(self) -> int:
      return np.prod(self.k.shape[:-1])

   @property
   def space_group(self) -> dict:
      return self._group

   @property
   def bvec(self) -> Any:
      return self._bvec

   @property
   def k(self) -> Any:
      return self._k











