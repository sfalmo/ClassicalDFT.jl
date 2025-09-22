using ClassicalDFT
using Test
using StaticArrays
using LinearAlgebra

@testset "Convolutions" begin
    @testset "1D" begin
        using ClassicalDFT: conv_1d_direct, conv_1d_fft

        dz = 0.01
        L = 10
        zs = dz/2:dz:L
        R1 = 1.0
        fs = zero(zs)
        fs[zs.<R1] .= 1.0
        fs[zs.≈R1] .= 0.5
        R2 = 0.7
        gs = zero(zs)
        gs[zs.<R2] .= 1.0
        gs[zs.≈R2] .= 0.5

        @test all(conv_1d_direct(fs, gs, dz) .≈ conv_1d_fft(fs, gs, dz))
    end

    @testset "convplan" begin
        using ClassicalDFT: conv_1d_fft, Convplan

        dx = 0.01
        L = 10
        xs = dx/2:dx:L
        R1 = 1.0
        fs = zero(xs)
        fs[xs.<R1] .= 1.0
        fs[xs.≈R1] .= 0.5
        R2 = 0.7
        gs = zero(xs)
        gs[xs.<R2] .= 1.0
        gs[xs.≈R2] .= 0.5
        R3 = 0.5
        hs = zero(xs)
        hs[xs.<R3] .= 1.0
        hs[xs.≈R3] .= 0.5

        convplan = Convplan(xs)

        result_plan = zero(xs)
        result_plan .+= conv_1d_fft(fs, gs, dx; convplan)
        result_plan .+= conv_1d_fft(fs, hs, dx; convplan)

        result_no_plan = zero(xs)
        result_no_plan .+= conv_1d_fft(fs, gs, dx)
        result_no_plan .+= conv_1d_fft(fs, hs, dx)

        @test maximum(abs, result_plan .- result_no_plan) < 1e-14
    end

    @testset "spherical" begin
        R = 10
        dr = 0.01
        geom = SphericalGeometry(R, dr)
        rs = geom.rs

        R1 = 1.0
        fs = zero(rs)
        fs[rs.<R1] .= 1.0
        fs[rs.≈R1] .= 0.5
        f⃗s = reinterpret(SVector{1,eltype(fs)}, copy(fs))

        R2 = 0.7
        gs = zero(rs)
        gs[rs.<R2] .= 1.0
        gs[rs.≈R2] .= 0.5

        @testset "forward-backward transform" begin
            using ClassicalDFT: fft, ifft

            result = ifft(SphericalGeometry, fft(SphericalGeometry, fs, rs), rs)
            @test maximum(abs, result .- fs) < 1e-14

            result = ifft(SphericalGeometry, fft(SphericalGeometry, f⃗s, rs), rs)
            diff = reinterpret(eltype(fs), result .- f⃗s)
            # The spherical fft of vectorial quantities introduces some numerical artifacts for small r
            @test maximum(abs, diff[rs.<0.1]) < 1e-2
            @test maximum(abs, diff[rs.>0.1 .&& rs.<1.0]) < 1e-5
            @test maximum(abs, diff[rs.>1.0]) < 1e-7
        end

        @testset "sphere intersection" begin
            function sphere_intersection(d; R1=1.0, R2=1.0)
                R1 > R2 || error("R1 must be larger than R2")
                if d >= R1 + R2
                    return 0
                end
                if d <= R1 - R2
                    return 4π / 3 * R2^3
                end
                (π * (R1 + R2 - d)^2 * (d^2 + 2 * d * R2 - 3 * R2^2 + 2 * d * R1 + 6 * R2 * R1 - 3 * R1^2)) / (12 * d)
            end

            reference = sphere_intersection.(rs; R1, R2)
            result = conv_func(geom)(fs, gs)
            diff = reference .- result
            @test maximum(abs, diff) < 1e-4
        end
    end

    @testset "spherical vs. spherical shell" begin
        using ClassicalDFT: weight_functions_radial, weight_functions_projected, conv, conv

        dr = 0.01
        R = 10
        rs = dr/2:dr:R

        fs = zero(rs)
        fs[rs.<4.5] .= 1.0
        fs[rs.<1.3] .= 0.0

        ω, ω⃗ = weight_functions_radial(rs, dr; weight_construction=:from_projected)
        ω̄, ω̄⃗ = weight_functions_projected(rs, dr)

        @test maximum(abs, conv(SphericalGeometry, fs, ω[3], rs) .- conv(SphericalShellGeometry, fs, ω̄[3], rs)) < 1e-13
        # some numerical inaccuracies are expected for the vectorial cases, the following are heuristic bounds
        @test maximum(norm, conv(SphericalGeometry, fs, ω⃗[2], rs) .- conv(SphericalShellGeometry, fs, ω̄⃗[2], rs)) < 0.0002
        f⃗s = reinterpret(SVector{1,eltype(fs)}, fs)
        @test maximum(abs, conv(SphericalGeometry, f⃗s, ω⃗[2], rs) .- conv(SphericalShellGeometry, f⃗s, ω̄⃗[2], rs)) < 0.0001
    end

    @testset "spherical shell vs. planar" begin
        using ClassicalDFT: weight_functions_projected, conv

        dr = 0.01
        L = 10
        R_inner = 1000
        R_outer = R_inner + L
        rs = R_inner+dr/2:dr:R_outer

        fs = zero(rs)
        fs[rs.<R_inner+4.0] .= 1.0
        fs[rs.<R_inner+2.0] .= 0.0

        ω̄, ω̄⃗ = weight_functions_projected(rs, dr)

        # spherical shell geometry should recover planar geometry in the limit of large inner radius
        # the following tolerances are heuristic
        @test maximum(abs, conv(CartesianGeometry{1}, fs, ω̄[3], dr) .- conv(SphericalShellGeometry, fs, ω̄[3], rs)) < 1e-4
        @test maximum(norm, conv(CartesianGeometry{1}, fs, ω̄⃗[2], dr) .- conv(SphericalShellGeometry, fs, ω̄⃗[2], rs)) < 2e-4
        f⃗s = reinterpret(SVector{1,eltype(fs)}, fs)
        @test maximum(abs, conv(CartesianGeometry{1}, f⃗s, ω̄⃗[2], dr) .- conv(SphericalShellGeometry, f⃗s, ω̄⃗[2], rs)) < 2e-3
    end

    @testset "Cartesian" begin
        using ClassicalDFT: CartesianGeometry, conv, fft, ifft

        dx = 0.01
        L = 10
        xs = dx/2:dx:L

        R1 = 1.0
        fs = zero(xs)
        fs[xs.<R1] .= 1.0
        fs[xs.≈R1] .= 0.5
        R2 = 0.7
        gs = zero(xs)
        gs[xs.<R2] .= 1.0
        gs[xs.≈R2] .= 0.5

        dy = 0.1
        ys = dy/2:dy:1
        dz = 0.1
        zs = dz/2:dz:1
        rs_axes = (xs, ys, zs)
        fs3d = repeat(fs, 1, length(ys), length(zs))
        gs3d = repeat(gs, 1, length(ys), length(zs))

        @testset "forward-backward transform" begin
            @test maximum(abs, fs .- ifft(CartesianGeometry{1}, fft(CartesianGeometry{1}, fs), length(fs))) < 1e-14
            @test maximum(abs, fs3d .- ifft(CartesianGeometry{3}, fft(CartesianGeometry{3}, fs3d), size(fs3d, 1))) < 1e-14
        end

        @testset "1D vs. 3D" begin
            @test maximum(abs, conv(CartesianGeometry{1}, fs, gs, dx) .- conv(CartesianGeometry{3}, fs3d, gs3d, dx * dy * dz)[:, 1, 1]) < 1e-14
            @test maximum(abs, conv(CartesianGeometry{1}, fs, gs, dx) .- conv(CartesianGeometry{3}, permutedims(fs3d, (3, 1, 2)), permutedims(gs3d, (3, 1, 2)), dx * dy * dz)[1, :, 1]) < 1e-14
            @test maximum(abs, conv(CartesianGeometry{1}, fs, gs, dx) .- conv(CartesianGeometry{3}, permutedims(fs3d, (2, 3, 1)), permutedims(gs3d, (2, 3, 1)), dx * dy * dz)[1, 1, :]) < 1e-14
        end
    end
end
