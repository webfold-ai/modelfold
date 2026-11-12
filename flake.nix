{
  # modelfold on the platform's Nix build layer (Tasmanian-Cloud/hosting-runtime, directory `nix/`).
  #   nix flake check                        fmt clippy test doc deny audit, one derivation each
  #   nix build .#checks.x86_64-linux.modelfold-clippy
  #   nix build .#modelfold-sbom             CycloneDX SBOM
  # modelfold is a library workspace (no binary, no image), so the gates are the product. Only
  # git-tracked files are visible to Nix: `git add` new files first.
  description = "modelfold (ML primitives) built with the tas-nix-build library";

  inputs = {
    # The build layer, pinned by revision (flake.lock holds the narHash of that tree).
    tas-nix.url = "git+https://github.com/Tasmanian-Cloud/hosting-runtime?dir=nix&rev=f718a65e1f09c633d858985ddfda126a8397de30&shallow=1";

    # Git dependencies named in Cargo.lock. Builders hold no credential, so each is a flake input
    # locked by rev and narHash, and reaches the build through `gitInputs` below.
    guardfold = {
      url = "git+https://github.com/Ptyktos/guardfold?rev=d9ef868bcc571c8518e918541c2edae41f48c71f&shallow=1";
      flake = false;
    };
    hashtrinity = {
      url = "git+https://github.com/Ptyktos/hashtrinity?rev=4dbdf4045791097f3c76c8e30e024a8361cb7b20&shallow=1";
      flake = false;
    };
    transcode = {
      url = "git+https://github.com/webfold-ai/transcode?rev=453f2e6c78748e9984476935486a74f412d33ec9&shallow=1";
      flake = false;
    };
  };

  outputs =
    { self, tas-nix, guardfold, hashtrinity, transcode, ... }:
    let
      system = "x86_64-linux";
      pkgs = tas-nix.inputs.nixpkgs.legacyPackages.${system};
      lib = pkgs.lib;

      # hashtrinity is vendored as a path dependency: its `hashtrinity_derive` reads
      # `../../src/proc_masq.rs`, outside its own package, which Crane's per-package git vendoring
      # cannot provide. `nix/Cargo.lock` is the committed Cargo.lock with only those two git sources
      # changed to path sources (every other locked version unchanged).
      rawManifest = builtins.readFile ./Cargo.toml;
      manifest = pkgs.writeText "Cargo.toml" (
        rawManifest
        + ''

          # nix flake: the pinned hashtrinity input, vendored (see flake.nix).
          [patch."https://github.com/Ptyktos/hashtrinity"]
          hashtrinity = { path = "vendor/hashtrinity" }
          hashtrinity_derive = { path = "vendor/hashtrinity/hashtrinity_derive" }
        ''
      );

      # The repository as tracked by git, with the patched manifest, the vendored hashtrinity and
      # the regenerated lock. Builders see only this derivation.
      src = pkgs.runCommand "modelfold-src" { } ''
        cp -r ${self} $out
        chmod -R u+w $out
        cp ${manifest} $out/Cargo.toml
        cp ${./nix/Cargo.lock} $out/Cargo.lock
        mkdir -p $out/vendor
        cp -r ${hashtrinity} $out/vendor/hashtrinity
        chmod -R u+w $out/vendor
      '';

      p = tas-nix.lib.mkRustPipeline {
        inherit system src;
        name = "modelfold";
        # `src` is an assembled derivation: the lock, the compiler and the source cleaning are given
        # explicitly (no import-from-derivation).
        lockFile = ./nix/Cargo.lock;
        toolchainFile = ./nix/no-toolchain-file;
        rustChannel = "1.97.0";
        cleanSource = false;
        # Library workspace: no binaries to build, so no `bins` packages.
        bins = { };
        # The repository's own cargo-deny policy: the advisory ignores (also used by the audit gate)
        # and the license allow-list.
        denyConfig = ./deny.toml;
        gitInputs = {
          "https://github.com/Ptyktos/guardfold" = guardfold;
          "https://github.com/webfold-ai/transcode" = transcode;
        };
      };
    in
    {
      packages.${system}.modelfold-sbom = p.sbom;
      checks.${system} = lib.mapAttrs' (g: v: lib.nameValuePair "modelfold-${g}" v) p.checks;
      apps.${system} = p.apps;
    };
}
