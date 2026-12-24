!    This file is part of ELPA.
!
!    The ELPA library was originally created by the ELPA consortium,
!    consisting of the following organizations:
!
!    - Max Planck Computing and Data Facility (MPCDF), formerly known as
!      Rechenzentrum Garching der Max-Planck-Gesellschaft (RZG),
!    - Bergische Universität Wuppertal, Lehrstuhl für angewandte
!      Informatik,
!    - Technische Universität München, Lehrstuhl für Informatik mit
!      Schwerpunkt Wissenschaftliches Rechnen ,
!    - Fritz-Haber-Institut, Berlin, Abt. Theorie,
!    - Max-Plack-Institut für Mathematik in den Naturwissenschaften,
!      Leipzig, Abt. Komplexe Strukutren in Biologie und Kognition,
!      and
!    - IBM Deutschland GmbH
!
!
!    More information can be found here:
!    http://elpa.mpcdf.mpg.de/
!
!    ELPA is free software: you can redistribute it and/or modify
!    it under the terms of the version 3 of the license of the
!    GNU Lesser General Public License as published by the Free
!    Software Foundation.
!
!    ELPA is distributed in the hope that it will be useful,
!    but WITHOUT ANY WARRANTY; without even the implied warranty of
!    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
!    GNU Lesser General Public License for more details.
!
!    You should have received a copy of the GNU Lesser General Public License
!    along with ELPA.  If not, see <http://www.gnu.org/licenses/>
!
!    ELPA reflects a substantial effort on the part of the original
!    ELPA consortium, and we ask you to respect the spirit of the
!    license that we chose: i.e., please contribute any changes you
!    may have back to the original ELPA library distribution, and keep
!    any derivatives of ELPA under the same license that we chose for
!    the original distribution, the GNU Lesser General Public License.
!
!
#include "config-f90.h"

! Repeats elpa_allocate, setup, setup_gpu, eigenvectors and elpa_deallocate, and checks
! that the used device memory does not grow, i.e. that elpa_deallocate also destroys the
! NCCL/RCCL communicators. ELPA creates them only with one MPI task per GPU.

#ifdef HAVE_64BIT_INTEGER_MATH_SUPPORT
#define TEST_INT_TYPE integer(kind=c_int64_t)
#define INT_TYPE c_int64_t
#else
#define TEST_INT_TYPE integer(kind=c_int32_t)
#define INT_TYPE c_int32_t
#endif

#ifdef HAVE_64BIT_INTEGER_MPI_SUPPORT
#define TEST_INT_MPI_TYPE integer(kind=c_int64_t)
#else
#define TEST_INT_MPI_TYPE integer(kind=c_int32_t)
#endif

#if TEST_NVIDIA_GPU == 1
#define GPU_KEY "nvidia-gpu"
#define GPU_MEM_GET_INFO "cudaMemGetInfo"
#else
#define GPU_KEY "amd-gpu"
#define GPU_MEM_GET_INFO "hipMemGetInfo"
#endif

#include "assert.h"

program test
   use elpa
   use test_util
   use test_setup_mpi
   use test_prepare_matrix
   use test_read_input_parameters
   use test_blacs_infrastructure
   use test_check_correctness
   use test_analytic
   use, intrinsic :: iso_c_binding
   implicit none

   interface
     function gpu_mem_get_info(free, total) result(istat) bind(C, name=GPU_MEM_GET_INFO)
       use, intrinsic :: iso_c_binding
       integer(kind=c_size_t) :: free, total
       integer(kind=c_int)    :: istat
     end function
   end interface

   ! the first cycles also fill caches of the GPU runtime
   integer, parameter                :: warmup_cycles = 3, cycles = 13
   integer(kind=c_size_t), parameter :: max_growth = 64 * 1024**2

   TEST_INT_TYPE                     :: na, nev, nblk
   TEST_INT_TYPE                     :: myid, nprocs, np_rows, np_cols, my_prow, my_pcol, na_rows, na_cols
   TEST_INT_TYPE                     :: my_blacs_ctxt, sc_desc(9), info, blacs_ok, status
   TEST_INT_MPI_TYPE                 :: mpierr
   real(kind=C_DOUBLE), allocatable  :: a(:,:), z(:,:), ev(:)
   type(output_t)                    :: write_to_file
   class(elpa_t), pointer            :: e
   integer(kind=c_int)               :: error_elpa
   integer(kind=c_size_t)            :: free, free_before, total
   integer                           :: cycle_

   call read_input_parameters(na, nev, nblk, write_to_file)
   call setup_mpi(myid, nprocs)

   if (elpa_init(CURRENT_API_VERSION) /= ELPA_OK) then
     print *, "ELPA API version not supported"
     stop 1
   endif

   do np_cols = NINT(SQRT(REAL(nprocs))), 2, -1
     if (mod(nprocs, np_cols) == 0) exit
   enddo
   np_rows = nprocs/np_cols

   call set_up_blacsgrid(int(mpi_comm_world,kind=BLAS_KIND), np_rows, np_cols, 'C', &
                         my_blacs_ctxt, my_prow, my_pcol)
   call set_up_blacs_descriptor(na, nblk, my_prow, my_pcol, np_rows, np_cols, &
                                na_rows, na_cols, sc_desc, my_blacs_ctxt, info, blacs_ok)
   assert(blacs_ok == 1)

   allocate(a(na_rows,na_cols), z(na_rows,na_cols), ev(na))

   status = 0
   free_before = 0
   do cycle_ = 1, cycles
     call prepare_matrix_analytic(na, a, nblk, myid, np_rows, np_cols, my_prow, my_pcol, print_times=.false.)

     e => elpa_allocate(error_elpa)
     assert_elpa_ok(error_elpa)
     call e%set("na", int(na,kind=c_int), error_elpa)
     assert_elpa_ok(error_elpa)
     call e%set("nev", int(nev,kind=c_int), error_elpa)
     assert_elpa_ok(error_elpa)
     call e%set("local_nrows", int(na_rows,kind=c_int), error_elpa)
     assert_elpa_ok(error_elpa)
     call e%set("local_ncols", int(na_cols,kind=c_int), error_elpa)
     assert_elpa_ok(error_elpa)
     call e%set("nblk", int(nblk,kind=c_int), error_elpa)
     assert_elpa_ok(error_elpa)
     call e%set("mpi_comm_parent", int(MPI_COMM_WORLD,kind=c_int), error_elpa)
     assert_elpa_ok(error_elpa)
     call e%set("process_row", int(my_prow,kind=c_int), error_elpa)
     assert_elpa_ok(error_elpa)
     call e%set("process_col", int(my_pcol,kind=c_int), error_elpa)
     assert_elpa_ok(error_elpa)
     assert_elpa_ok(e%setup())
     call e%set("solver", ELPA_SOLVER_1STAGE, error_elpa)
     assert_elpa_ok(error_elpa)
     call e%set(GPU_KEY, 1_c_int, error_elpa)
     assert_elpa_ok(error_elpa)
     assert_elpa_ok(e%setup_gpu())

     call e%eigenvectors(a, ev, z, error_elpa)
     assert_elpa_ok(error_elpa)

     call elpa_deallocate(e, error_elpa)
     assert_elpa_ok(error_elpa)

     assert(gpu_mem_get_info(free, total) == 0)
     if (myid == 0) print '(a,i0,a,i0,a)', "cycle ", cycle_, ": ", (total - free)/1024**2, " MiB device memory in use"
     if (cycle_ == warmup_cycles) free_before = free
   enddo

   if (free_before - free > max_growth) then
     print '(a,i0,a,i0,a)', "ERROR: task ", myid, " lost ", (free_before - free)/1024**2, " MiB of device memory"
     status = 1
   endif

   if (check_correctness_analytic(na, nev, ev, z, nblk, myid, np_rows, np_cols, my_prow, my_pcol, &
                                  .true., .true., print_times=.false.) /= 0) status = 1

   deallocate(a, z, ev)
   call elpa_uninit(error_elpa)
   call blacs_gridexit(my_blacs_ctxt)
   call mpi_finalize(mpierr)

   if (status /= 0) stop 1
end program
