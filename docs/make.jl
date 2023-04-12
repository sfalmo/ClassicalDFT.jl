using Documenter, ClassicalDFT

makedocs(
    modules=[ClassicalDFT],
    sitename="ClassicalDFT.jl",
    format=Documenter.HTML(
        edit_link=nothing
    ),
    pages=[
        "Home" => "index.md",
        "Guide" => "guide.md",
        "Library" => [
            "Geometries" => "geometries.md",
            "Functionals" => "functionals.md",
            "Minimization" => "minimization.md",
            "Callbacks" => "callbacks.md",
        ]
    ]
)
