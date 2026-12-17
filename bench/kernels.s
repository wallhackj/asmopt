	.file	"kernels.c"
	.text
	.p2align 4
	.globl	k1_chain
	.type	k1_chain, @function
k1_chain:
	testq	%rsi, %rsi
	je	.L4
	leaq	(%rdi,%rsi,8), %rcx
	movl	$1, %eax
	movabsq	$6364136223846793005, %rdx
	.p2align 5
	.p2align 4
	.p2align 3
.L3:
	imulq	%rdx, %rax
	addq	$8, %rdi
	addq	-8(%rdi), %rax
	cmpq	%rcx, %rdi
	jne	.L3
	xorl	%edx, %edx
	xorl	%ecx, %ecx
	xorl	%esi, %esi
	xorl	%edi, %edi
	ret
	.p2align 4,,10
	.p2align 3
.L4:
	movl	$1, %eax
	xorl	%edx, %edx
	xorl	%ecx, %ecx
	xorl	%esi, %esi
	xorl	%edi, %edi
	ret
	.size	k1_chain, .-k1_chain
	.p2align 4
	.globl	k2_ilp
	.type	k2_ilp, @function
k2_ilp:
	cmpq	$3, %rsi
	jbe	.L10
	shrq	$2, %rsi
	movq	%rdi, %rdx
	xorl	%r8d, %r8d
	xorl	%eax, %eax
	movabsq	$-7046029254386353131, %r10
	salq	$5, %rsi
	movabsq	$1609587929392839161, %r9
	leaq	(%rsi,%rdi), %r11
	xorl	%edi, %edi
	xorl	%esi, %esi
	.p2align 6
	.p2align 4
	.p2align 3
.L9:
	movq	(%rdx), %rcx
	addq	$32, %rdx
	xorq	%r10, %rcx
	addq	%rcx, %rsi
	movq	-24(%rdx), %rcx
	leaq	(%rcx,%rcx,2), %rcx
	addq	%rcx, %rax
	movq	-16(%rdx), %rcx
	addq	%r9, %rcx
	xorq	%rcx, %r8
	movq	-8(%rdx), %rcx
	orq	$1, %rcx
	addq	%rcx, %rdi
	cmpq	%rdx, %r11
	jne	.L9
	xorq	%rsi, %rax
	xorq	%r8, %rax
	xorq	%rdi, %rax
	xorl	%edx, %edx
	xorl	%ecx, %ecx
	xorl	%esi, %esi
	xorl	%edi, %edi
	xorl	%r8d, %r8d
	xorl	%r9d, %r9d
	xorl	%r10d, %r10d
	xorl	%r11d, %r11d
	ret
	.p2align 4,,10
	.p2align 3
.L10:
	xorl	%eax, %eax
	xorl	%edx, %edx
	xorl	%ecx, %ecx
	xorl	%esi, %esi
	xorl	%edi, %edi
	xorl	%r8d, %r8d
	xorl	%r9d, %r9d
	xorl	%r10d, %r10d
	xorl	%r11d, %r11d
	ret
	.size	k2_ilp, .-k2_ilp
	.p2align 4
	.globl	k3_gather
	.type	k3_gather, @function
k3_gather:
	testq	%rdx, %rdx
	je	.L15
	leaq	(%rsi,%rdx,4), %rcx
	xorl	%eax, %eax
	.p2align 4
	.p2align 4
	.p2align 3
.L14:
	movl	(%rsi), %edx
	addq	$4, %rsi
	addq	(%rdi,%rdx,8), %rax
	cmpq	%rsi, %rcx
	jne	.L14
	xorl	%edx, %edx
	xorl	%ecx, %ecx
	xorl	%esi, %esi
	xorl	%edi, %edi
	ret
	.p2align 4,,10
	.p2align 3
.L15:
	xorl	%eax, %eax
	xorl	%edx, %edx
	xorl	%ecx, %ecx
	xorl	%esi, %esi
	xorl	%edi, %edi
	ret
	.size	k3_gather, .-k3_gather
	.ident	"GCC: (GNU) 15.3.0"
	.section	.note.GNU-stack,"",@progbits
