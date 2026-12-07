{
  description = "Remove a known metronome click from rehearsal recordings";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-26.05";

  outputs =
    { nixpkgs, ... }:
    let
      lib = nixpkgs.lib;
      systems = [
        "aarch64-darwin"
        "aarch64-linux"
        "x86_64-linux"
      ];
      forAllSystems = f: lib.genAttrs systems (system: f nixpkgs.legacyPackages.${system});
    in
    {
      # `nix develop`, then `uv run remove_click.py ../<recording>` or `uv run pytest`.
      # Nix provides uv and the interpreter; uv installs the libraries pinned in uv.lock into .venv.
      devShells = forAllSystems (pkgs: {
        default = pkgs.mkShell {
          packages = [
            pkgs.uv
            pkgs.python313
          ];
          env = {
            UV_PYTHON = pkgs.python313.interpreter;
            UV_PYTHON_DOWNLOADS = "never";
          }
          // lib.optionalAttrs pkgs.stdenv.hostPlatform.isLinux {
            # the PyPI wheels (numpy, scipy, soundfile) expect these next to a non-Nix libc
            LD_LIBRARY_PATH = lib.makeLibraryPath [
              pkgs.stdenv.cc.cc.lib
              pkgs.zlib
            ];
          };
        };
      });
    };
}
