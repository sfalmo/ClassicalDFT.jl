using ClassicalDFT

function main()
    L = 10
    dz = 1 // 100
    geom = PlanarGeometry(L, dz)
    zs = geom.zs
    Vext = zero(zs)
    Vext[zs.<1.0.||zs.>L-1.0] .= Inf
    μ = 5.0
    functional = RosenfeldFMTFunctional(geom)
    solver = PicardIterationSolver()
    callbacks = [PrintInfoCallback(), PrintΩCallback(), PlotCallback()]
    solve(solver, functional, Vext, μ; callbacks)
end

main()
