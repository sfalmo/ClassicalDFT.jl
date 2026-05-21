using Documenter, ClassicalDFT

# for precompilation of extensions
using Plots

ENV["GKSwstype"] = "100"  # To avoid warnings due to Plots backend

makedocs(
    modules=[ClassicalDFT],
    sitename="ClassicalDFT.jl",
    repo=Documenter.Remotes.GitLab("gitlab.uni-bayreuth.de", "bt306964", "ClassicalDFT.jl"),
    format=Documenter.HTML(
        edit_link=nothing,
        mathengine=Documenter.KaTeX(Dict(:macros => Dict("\\vec" => "\\mathbf{#1}")))
    ),
    pages=[
        "Home" => "index.md",
        "Theoretical background" => "theory.md",
        "Getting started" => "basics.md",
        "Examples" => "examples.md",
        "Extensions" => "extensions.md",
        "API Reference" => [
            "Public" => "public.md",
            "Internal" => "internal.md",
        ],
        "Development guide" => "dev.md"
    ]
)
