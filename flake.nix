{
  description = "token-bombing: contradiction-lexicon decoding intervention (nix provides tools, uv manages python)";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-25.11";

  outputs = { self, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs { inherit system; };
    in {
      devShells.${system} = {
        default = pkgs.mkShell {
          packages = with pkgs; [ uv git ];
          shellHook = ''
            export HF_HOME=$PWD/.hf-cache
          '';
        };
        report = pkgs.mkShell { packages = with pkgs; [ pandoc typst ]; };
      };
    };
}
