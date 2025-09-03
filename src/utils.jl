dirac(x, dx) = abs(x) < eps(one(x)) ? 1.0 / dx : 0.0

function heaviside(x, x0=0.5)
    if abs(x) < eps(one(x))
        return x0
    end
    if x > 0.0
        return 1.0
    end
    0.0
end

function eps_to_zero!(a, epsval=eps(10*maximum(abs, a)))
    replace!(x -> abs(x) > epsval ? x : zero(x), a)
end
