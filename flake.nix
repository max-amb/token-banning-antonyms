{
  description = "token-bombing: contradiction-lexicon decoding intervention (see Research/token_bombing.md)";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-26.11";

  outputs = { self, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs { inherit system; };
      py = pkgs.python312.withPackages (ps: with ps; [
        torch
        transformers
        numpy
        matplotlib
        pytest
        nltk
        openai
      ]);
    in {
      devShells.${system}.default = pkgs.mkShell {
        packages = [ py pkgs.git ];
        shellHook = ''
          export HF_HOME=$PWD/.hf-cache
          export PYTHONPATH=$PWD/src:$PYTHONPATH
        '';
      };
    };
}
