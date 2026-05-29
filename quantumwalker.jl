using QuantumSavory
using QuantumOpticsBase: GenericBasis, SpinBasis, Ket, DenseOperator
using Printf

# Position labels:
#   p = 1 ↔ |100⟩
#   p = 2 ↔ |010⟩
#   p = 3 ↔ |001⟩
const poslabels = ["|100⟩", "|010⟩", "|001⟩"]

const Npos = 3
const Nspin = 2
const ↑ = 1
const ↓ = 2

bpos  = GenericBasis(Npos)        # position Hilbert space
bspin = SpinBasis(1//2)           # spin/coin Hilbert space
b_full     = bpos ⊗ bspin              # full Hilbert space

# QuantumOpticsBase tensor ordering for bpos ⊗ bspin:
# index = position + (spin - 1)*Npos
idx(p, s) = p + (s - 1) * Npos

function ket_ps(p, s)
    data = zeros(ComplexF64, Npos * Nspin)
    data[idx(p, s)] = 1.0
    return Ket(b_full, data)
end

function normalize_ket(ψ)
    return ψ / sqrt(sum(abs2, ψ.data))
end

"""
Coin operator acting only on spin.

Default is Hadamard:
    |↑⟩ -> (|↑⟩ + |↓⟩)/√2
    |↓⟩ -> (|↑⟩ - |↓⟩)/√2
"""
function coin_operator()
    C = ComplexF64[
        1/sqrt(2)   1/sqrt(2)
        1/sqrt(2)  -1/sqrt(2)
    ]

    U = zeros(ComplexF64, Npos*Nspin, Npos*Nspin)

    for p in 1:Npos
        for sin in 1:Nspin, sout in 1:Nspin
            U[idx(p, sout), idx(p, sin)] = C[sout, sin]
        end
    end

    return DenseOperator(b_full, b_full, U)
end

"""
Conditional shift on a 3-site ring:

    spin ↑ : |p⟩ -> |p+1 mod 3⟩
    spin ↓ : |p⟩ -> |p-1 mod 3⟩

This keeps the walk unitary on the 3-dimensional position space.
"""
function shift_operator()
    U = zeros(ComplexF64, Npos*Nspin, Npos*Nspin)

    right(p) = p == Npos ? 1 : p + 1
    left(p)  = p == 1    ? Npos : p - 1

    for p in 1:Npos
        U[idx(right(p), ↑), idx(p, ↑)] = 1.0
        U[idx(left(p),  ↓), idx(p, ↓)] = 1.0
    end

    return DenseOperator(b_full, b_full, U)
end

function position_probs(ψ)
    return [
        abs2(ψ.data[idx(p, ↑)]) + abs2(ψ.data[idx(p, ↓)])
        for p in 1:Npos
    ]
end

function run_walk(; steps=8)
    C = coin_operator()
    S = shift_operator()

    # One time step: coin first, then conditional shift.
    Ustep = S * C

    # Initial state: |100⟩ ⊗ |↑⟩.
    # Change this line to use a different spin state.
    ψ0 = ket_ps(1, ↑)

    # Store the state in a QuantumSavory register.
    # Slot 1 = position subsystem, slot 2 = spin subsystem.
    reg = Register([Qumode(), Qubit()])
    initialize!(reg[1:2], ψ0)

    println("t      |100⟩      |010⟩      |001⟩")
    println("--------------------------------------")

    for t in 0:steps
        ψ = reg.staterefs[1].state[]
        probs = position_probs(ψ)

        @printf("%2d   %9.5f  %9.5f  %9.5f\n",
                t, probs[1], probs[2], probs[3])

        t == steps && break
        apply!(reg[1:2], Ustep)
    end

    return reg
end

reg = run_walk(steps=8)
