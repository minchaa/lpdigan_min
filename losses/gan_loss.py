import torch
import torch.nn as nn


class GANLoss(nn.Module):
    """Combined adversarial (BCE) and L1 reconstruction loss for LPDi GAN."""

    def __init__(self, lambda_l1=100.0):
        super().__init__()
        self.bce = nn.BCELoss()
        self.l1 = nn.L1Loss()
        self.lambda_l1 = lambda_l1

    def discriminator_loss(self, D, real_images, fake_images):
        """Compute discriminator loss: maximize log D(real) + log(1-D(fake))"""
        pred_real = D(real_images)
        loss_real = self.bce(pred_real, torch.ones_like(pred_real))

        pred_fake = D(fake_images.detach())
        loss_fake = self.bce(pred_fake, torch.zeros_like(pred_fake))

        return (loss_real + loss_fake) * 0.5

    def generator_loss(self, D, fake_images, real_images):
        """Compute generator loss: adversarial + lambda * L1"""
        pred_fake = D(fake_images)
        loss_adv = self.bce(pred_fake, torch.ones_like(pred_fake))
        loss_l1 = self.l1(fake_images, real_images) * self.lambda_l1

        return loss_adv + loss_l1, loss_adv, loss_l1
