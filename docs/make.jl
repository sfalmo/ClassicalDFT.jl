using Documenter, ClassicalDFT

makedocs(
    sitename="ClassicalDFT.jl",
    format=Documenter.HTML(
        edit_link=nothing
    ),
    pages=[
        "First steps" => "index.md",
        "Examples" => "examples.md",
        "Geometries" => "geometries.md",
        "Functionals" => "functionals.md",
        "Minimization" => "minimization.md",
        "Callbacks" => "callbacks.md",
    ]
)
