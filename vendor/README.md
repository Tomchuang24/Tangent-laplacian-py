# Vendored native dependencies

The native CMake build never fetches dependencies from the network.

- Geometry Central: https://github.com/nmwsharp/geometry-central
  revision `391d787f7885b4143183efccd7581735dd7b140b`.
  Source/include/CMake directories and bundled small header dependencies copied
  from the user's existing checkout. Original MIT license retained.
- Eigen 3.3.8: https://gitlab.com/libeigen/eigen
  revision `dc252fbf00079ccab57948a164b1421703fe4361`.
  Header directories and COPYING files retained. The native implementation uses
  Eigen's core, geometry, sparse, QR and self-adjoint eigensolver modules.
- Geometry Central's nanoflann, nanort and happly headers retain their respective
  original notices. Their notices/licenses are also installed with the extension.

No upstream source files have been modified. The top-level CMake target supplies
the Eigen target and disables SuiteSparse, avoiding upstream fallback downloads.
