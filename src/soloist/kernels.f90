!> The inner loops of the mode fit. Every subroutine does what the numpy function of its name does, see compiled.py.
!> Arrays of numpy arrive with their axes in reverse order, and their indices count from zero.
module kernels
  use, intrinsic :: iso_c_binding, only: int => c_int64_t, dp => c_double
  implicit none
  private
  real(dp), parameter :: pi = acos(-1.0_dp)
  integer, parameter :: together = 8  ! factors under one logarithm

contains

  ! ---------------------------------------------------------------- peakbag/spectrum.py

  subroutine add_lines(lines, freq, lower, upper, centre, height, scale, mean) bind(c)
    integer(int), value :: lines
    integer(int), intent(in) :: lower(lines), upper(lines)
    real(dp), intent(in) :: freq(*), centre(lines), height(lines), scale(lines)
    real(dp), intent(inout) :: mean(*)
    integer(int) :: c, i
    do c = 1, lines
      !$omp simd
      do i = lower(c) + 1, upper(c)
        mean(i) = mean(i) + height(c) / (1 + ((freq(i) - centre(c)) * scale(c))**2)
      end do
    end do
  end subroutine

  real(dp) function compare_lines(bins, lines, freq, power, lower, upper, centre, height, scale, mean, score, sums) &
      result(loss) bind(c)
    integer(int), value :: bins, lines
    integer(int), intent(in) :: lower(lines), upper(lines)
    real(dp), intent(in) :: freq(bins), power(bins), centre(lines), height(lines), scale(lines)
    real(dp), intent(inout) :: mean(bins)
    real(dp), intent(out) :: score(bins), sums(lines, 3)
    integer(int) :: c, i
    real(dp) :: ratio, t, u, y, first, second, third
    call add_lines(lines, freq, lower, upper, centre, height, scale, mean)
    loss = 0
    !$omp simd private(ratio) reduction(+:loss)
    do i = 1, bins
      ratio = power(i) / mean(i)
      loss = loss + ratio
      score(i) = (1 - ratio) / mean(i)
    end do
    do i = 1, bins, together
      loss = loss + log(product(mean(i:min(i + together - 1, bins))))
    end do
    do c = 1, lines
      first = 0; second = 0; third = 0
      !$omp simd private(t, u, y) reduction(+:first, second, third)
      do i = lower(c) + 1, upper(c)
        t = (freq(i) - centre(c)) * scale(c)
        u = 1 / (1 + t * t)
        y = u * score(i)
        second = second + y
        y = u * y
        first = first + t * y
        third = third + y
      end do
      sums(c, :) = [first, second, third]
    end do
  end function

  subroutine line_slopes(lines, bins, freq, mean, lower, upper, centre, scale, first, slopes) bind(c)
    integer(int), value :: lines, bins, first
    integer(int), intent(in) :: lower(lines), upper(lines)
    real(dp), intent(in) :: freq(bins), mean(bins), centre(lines), scale(lines)
    real(dp), intent(out) :: slopes(bins, lines, 3)
    integer(int) :: c, i
    real(dp) :: t, shape, u
    slopes = 0
    do c = 1, lines
      !$omp simd private(t, shape, u)
      do i = max(lower(c) - first, 0_int) + 1, min(upper(c) - first, bins)
        t = (freq(i) - centre(c)) * scale(c)
        shape = 1 / (1 + t * t)
        u = shape / mean(i)
        slopes(i, c, 1) = t * shape * u
        slopes(i, c, 2) = u
        slopes(i, c, 3) = u - 2 * shape * u
      end do
    end do
  end subroutine
end module
