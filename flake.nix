{
  description = "fluenz: lattice_scorer development shell (FHS environment for uv-managed CPython and manylinux wheels)";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  };

  outputs = { self, nixpkgs }:
    let
      systems = [ "x86_64-linux" "aarch64-linux" ];
      forAllSystems = f: nixpkgs.lib.genAttrs systems (system: f nixpkgs.legacyPackages.${system});

      # Libraries that uv-managed CPython and manylinux wheels (torch,
      # onnxruntime, pyarrow, ...) expect to find in a standard FHS layout.
      fhsLibs = pkgs: with pkgs; [
        uv
        stdenv.cc.cc.lib
        zlib
        zstd
        bzip2
        xz
        libffi
        openssl
        expat
        ncurses
        readline
        sqlite
        util-linux
        cacert
        # ROCm torch (rocm extra): libdrm supplies /usr/share/libdrm/amdgpu.ids,
        # which the pip ROCm SDK reads to name AMD GPUs; no system ROCm needed.
        libdrm
      ];

      # `uv` on PATH is itself a buildFHSEnv wrapper: uv and every Python
      # process it starts run inside the FHS sandbox (standard loader at
      # /lib64/ld-linux-x86-64.so.2, libstdc++, zlib, ...). Wrapping the
      # command keeps `nix develop -c sh -c '... uv ...'` working, unlike the
      # buildFHSEnv `.env` shell whose hook execs into the sandbox.
      fhsUv = pkgs: pkgs.buildFHSEnv {
        name = "uv";
        targetPkgs = fhsLibs;
        runScript = "uv";
      };
    in
    {
      devShells = forAllSystems (pkgs: {
        default = pkgs.mkShell {
          packages = [ (fhsUv pkgs) ];
          # Use only uv-managed CPython (pinned by lattice_scorer/.python-version).
          UV_PYTHON_PREFERENCE = "only-managed";
        };
      });
    };
}
