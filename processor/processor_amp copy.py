import logging, pdb
import os
import time
import torch
import torch.nn as nn
from utils.meter import AverageMeter
from utils.metrics import R1_mAP_eval, R1_mAP
from torch.cuda import amp
import torch.distributed as dist
import numpy
import torchvision.transforms as transforms
from PIL import Image
from loss import multiModalMarginLossNew
from loss import cdc
from loss import hetero_loss

from torch.nn.functional import kl_div
import torch.nn.functional as F



def sup_contrastive_loss(feat1, feat2, labels, temperature=0.07):
    """
    feat1, feat2: [B, C] normalized
    labels: [B]
    """
    # 归一化
    feat1 = F.normalize(feat1, dim=1)
    feat2 = F.normalize(feat2, dim=1)
    
    B = feat1.shape[0]
    feats = torch.cat([feat1, feat2], dim=0)  # [2B, C]
    labels = labels.repeat(2)  # [2B]

    sim_matrix = torch.matmul(feats, feats.T) / temperature  # [2B, 2B]

    mask = labels.unsqueeze(0) == labels.unsqueeze(1)  # [2B, 2B]
    mask.fill_diagonal_(0)  # 排除自己
    if mask.sum() < 1:
        return torch.tensor(0.0, device=feat1.device)
    exp_sim = torch.exp(sim_matrix) * mask.float()
    log_prob = sim_matrix - torch.log(exp_sim.sum(dim=1, keepdim=True) + 1e-12)
    loss = - (mask.float() * log_prob).sum() / mask.sum()
    return loss

def patch_level_contrastive_loss(featR, featN, featT, labels):

    patchR = featR[:, 1:, :].mean(dim=1)
    patchN = featN[:, 1:, :].mean(dim=1)
    patchT = featT[:, 1:, :].mean(dim=1)

    loss = (
        sup_contrastive_loss(patchR, patchN, labels) +
        sup_contrastive_loss(patchR, patchT, labels) +
        sup_contrastive_loss(patchN, patchT, labels)
    ) / 3.0

    return loss

def KL_loss(a, b):
    log_pa = F.log_softmax(a, dim=-1)
    log_pb = F.log_softmax(b, dim=-1)
    pa = F.softmax(a, dim=-1)
    pb = F.softmax(b, dim=-1)

    loss_ab = F.kl_div(log_pa, pb, reduction='batchmean')
    loss_ba = F.kl_div(log_pb, pa, reduction='batchmean')

    return torch.minimum(loss_ab, loss_ba)


def MC_loss(scoreR, scoreN, scoreT):
    return KL_loss(scoreR, scoreN) + KL_loss(scoreT, scoreN)

def cross_modal_contrastive_loss(feat_a, feat_b, target, temperature=0.07):
    feat_a = F.normalize(feat_a, dim=1)
    feat_b = F.normalize(feat_b, dim=1)

    logits = torch.matmul(feat_a, feat_b.t()) / temperature

    labels = target.view(-1, 1)
    pos_mask = torch.eq(labels, labels.t()).float().to(feat_a.device)

    pos_count = pos_mask.sum(dim=1)
    valid = pos_count > 0

    log_prob_ab = F.log_softmax(logits, dim=1)
    loss_ab = -(pos_mask * log_prob_ab).sum(dim=1) / (pos_count + 1e-6)

    log_prob_ba = F.log_softmax(logits.t(), dim=1)
    loss_ba = -(pos_mask * log_prob_ba).sum(dim=1) / (pos_count + 1e-6)

    return 0.5 * (loss_ab[valid].mean() + loss_ba[valid].mean())

def get_model_attr(model, attr_name, default=None):
    model_ref = model.module if hasattr(model, 'module') else model
    return getattr(model_ref, attr_name, default)


def get_model_state_dict(model):
    return model.module.state_dict() if hasattr(model, 'module') else model.state_dict()


def do_train(cfg,
             model,
             center_criterion,
             train_loader,
             val_loader,
             optimizer,
             optimizer_center,
             scheduler,
             loss_fn,
             num_query, local_rank,):
    log_period = cfg.SOLVER.LOG_PERIOD
    checkpoint_period = cfg.SOLVER.CHECKPOINT_PERIOD
    eval_period = cfg.SOLVER.EVAL_PERIOD

    device = "cuda"
    epochs = cfg.SOLVER.MAX_EPOCHS

    logger = logging.getLogger("transreid.image_train")
    logger.info('start training')
    _LOCAL_PROCESS_GROUP = None

    if device:
        model.to(local_rank)

        if torch.cuda.device_count() > 1 and cfg.MODEL.DIST_TRAIN:
            print('Using {} GPUs for training'.format(torch.cuda.device_count()))
            model = torch.nn.parallel.DistributedDataParallel(
                model, device_ids=[local_rank], find_unused_parameters=True
            )

    loss_meter = AverageMeter()
    acc_meter = AverageMeter()
    acc_meter1 = AverageMeter()
    acc_meter2 = AverageMeter()
    acc_meter3 = AverageMeter()

    if cfg.DATASETS.NAMES == "MSVR310":
        evaluator = R1_mAP(num_query, max_rank=50, feat_norm=cfg.TEST.FEAT_NORM)
    else:
        evaluator = R1_mAP_eval(num_query, max_rank=50, feat_norm=cfg.TEST.FEAT_NORM)
    evaluator.reset()

    scaler = amp.GradScaler()
    best_index = {'mAP': 0, "Rank-1": 0, 'Rank-5': 0, 'Rank-10': 0}

    for epoch in range(1, epochs + 1):
        start_time = time.time()
        loss_meter.reset()
        acc_meter.reset()
        acc_meter1.reset()
        acc_meter2.reset()
        acc_meter3.reset()

        evaluator.reset()
        scheduler.step(epoch)
        model.train()

        # -------------------------
        # train
        # -------------------------
        for n_iter, (img1, img2, img3, vid, target_cam, _, flare_label) in enumerate(train_loader):
            optimizer.zero_grad()
            optimizer_center.zero_grad()

            img1 = img1.to(device)
            img2 = img2.to(device)
            img3 = img3.to(device)
            target = vid.to(device)
            target_cam = target_cam.to(device)
            flare_label = flare_label.to(device)

            with torch.amp.autocast("cuda", enabled=True):
                mode1, mode2, mode3, RFeat, scoreR_forlabel, NFeat, scoreN_forlabel , mode_fusion= model(
                    img1, img2, img3, target, flare_label=flare_label
                )

                loss1 = loss_fn(mode1[0], mode1[1], target, target_cam)
                loss2 = loss_fn(mode2[0], mode2[1], target, target_cam)
                loss3 = loss_fn(mode3[0], mode3[1], target, target_cam)
                fusion_loss = torch.tensor(0.0, device=target.device)

                if mode_fusion is not None:
                    fusion_loss = loss_fn(mode_fusion[0], mode_fusion[1], target, target_cam)
                mcloss = torch.tensor(0.0, device=target.device)
                kl_loss = torch.tensor(0.0, device=target.device)

                loss = loss1 + loss2 + loss3#+ 0.5 * fusion_loss
               

                feat_r = mode1[1][0] if isinstance(mode1[1], list) else mode1[1]
                feat_n = mode2[1][0] if isinstance(mode2[1], list) else mode2[1]
                feat_t = mode3[1][0] if isinstance(mode3[1], list) else mode3[1]

                feat_r_norm = F.normalize(feat_r, dim=1)
                feat_n_norm = F.normalize(feat_n, dim=1)
                feat_t_norm = F.normalize(feat_t, dim=1)
                '''   
                align_loss = (
                    F.mse_loss(feat_r_norm, feat_n_norm.detach()) +
                    F.mse_loss(feat_r_norm, feat_t_norm.detach()) +
                    F.mse_loss(feat_n_norm, feat_t_norm.detach())
                )
                '''

                align_loss = (
                    sup_contrastive_loss(feat_r, feat_n, target) +
                    sup_contrastive_loss(feat_r, feat_t, target) +
                    sup_contrastive_loss(feat_n, feat_t, target)
                ) / 3.0
                patch_loss = patch_level_contrastive_loss(
                    featR, featN, featT, target
                )
                '''
                cm_contrast_loss = (
                    cross_modal_contrastive_loss(feat_r, feat_n, target) +
                    cross_modal_contrastive_loss(feat_r, feat_t, target) +
                    cross_modal_contrastive_loss(feat_n, feat_t, target)
                ) / 3.0
                '''
                loss = loss + 0.05 * align_loss+ 0.05 * patch_loss 
                
                # ===== SG-MPR consistency loss =====
                sgmpr_cons_loss = torch.tensor(0.0, device=loss.device)

                model_ref = model.module if hasattr(model, "module") else model

                if hasattr(model_ref, "sg_mpr") and model_ref.sg_mpr is not None:
                    if getattr(model_ref.sg_mpr, "last_cons_loss", None) is not None:
                        sgmpr_cons_loss = model_ref.sg_mpr.last_cons_loss

                sgmpr_cons_weight = getattr(cfg.MODEL, "SG_MPR_CONS_LOSS_WEIGHT", 0.01)

                loss = loss + sgmpr_cons_weight * sgmpr_cons_loss
                # ===== SSAA semantic auxiliary loss =====
                ssaa_loss = torch.tensor(0.0, device=loss.device)

                model_ref = model.module if hasattr(model, "module") else model

                if getattr(model_ref, "last_ssaa_loss", None) is not None:
                    ssaa_loss = model_ref.last_ssaa_loss
                    loss = loss + ssaa_loss

                if get_model_attr(model, 'use_mfmp', False):
                    if scoreR_forlabel is not None and scoreN_forlabel is not None:
                        kl_loss = 0.8 * KL_loss(scoreR_forlabel, scoreN_forlabel)
                        loss = loss + kl_loss

                if get_model_attr(model, 'use_mcloss', False):
                    mcloss = MC_loss(mode1[0][0], mode2[0][0], mode3[0][0])
                    loss = loss + mcloss

                # -------- 调试检查 --------
                if not torch.isfinite(loss1):
                    print("loss1 is not finite:", loss1)
                    raise RuntimeError("loss1 is NaN/Inf")
                if not torch.isfinite(loss2):
                    print("loss2 is not finite:", loss2)
                    raise RuntimeError("loss2 is NaN/Inf")
                if not torch.isfinite(loss3):
                    print("loss3 is not finite:", loss3)
                    raise RuntimeError("loss3 is NaN/Inf")
                if not torch.isfinite(kl_loss):
                    print("kl_loss is not finite:", kl_loss)
                    print("scoreR_forlabel None?", scoreR_forlabel is None)
                    print("scoreN_forlabel None?", scoreN_forlabel is None)
                    raise RuntimeError("kl_loss is NaN/Inf")
                if not torch.isfinite(mcloss):
                    print("mcloss is not finite:", mcloss)
                    raise RuntimeError("mcloss is NaN/Inf")
                if not torch.isfinite(loss):
                    print("total loss is not finite:", loss)
                    print("loss1:", loss1, "loss2:", loss2, "loss3:", loss3)
                    print("kl_loss:", kl_loss, "mcloss:", mcloss)
                    raise RuntimeError("total loss is NaN/Inf")
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            '''
            loss.backward()
            optimizer.step()
            '''
            '''
            if 'center' in cfg.MODEL.METRIC_LOSS_TYPE:
                for param in center_criterion.parameters():
                    param.grad.data *= (1. / cfg.SOLVER.CENTER_LOSS_WEIGHT)
                scaler.step(optimizer_center)
                scaler.update()
            '''
            if 'center' in cfg.MODEL.METRIC_LOSS_TYPE:
                for param in center_criterion.parameters():
                    if param.grad is not None:
                        param.grad.data *= (1. / cfg.SOLVER.CENTER_LOSS_WEIGHT)
                optimizer_center.step()

            acc = (mode1[0][0].max(1)[1] == target).float().mean()
            acc1 = (mode2[0][0].max(1)[1] == target).float().mean()
            acc2 = (mode3[0][0].max(1)[1] == target).float().mean()

            loss_meter.update(loss.item(), img1.shape[0])
            acc_meter.update(acc, 1)
            acc_meter1.update(acc1, 1)
            acc_meter2.update(acc2, 1)

            torch.cuda.synchronize()

            if (n_iter + 1) % log_period == 0:
                logger.info(
                    "Epoch[{}] Iteration[{}/{}] Loss: {:.3f}, Acc: {:.3f},Acc1: {:.3f},Acc2: {:.3f}, Base Lr: {:.2e},biloss:{:.3f},icloss:{:.3f}, align:{:.5f}, ssaa:{:.5f}, loss1:{:.3f}, loss2:{:.3f}, loss3:{:.3f}, fusion:{:.3f},total_loss:{:.3f}"
                    .format(
                        epoch, (n_iter + 1), len(train_loader),
                        loss_meter.avg, acc_meter.avg, acc_meter1.avg, acc_meter2.avg,
                        scheduler._get_lr(epoch)[0],
                        kl_loss.item(), mcloss.item(),align_loss.item(), ssaa_loss.item(),
                        loss1.item(), loss2.item(), loss3.item(), fusion_loss.item(),loss.item()
                    )
                )

        end_time = time.time()
        time_per_batch = (end_time - start_time) / (n_iter + 1)

        if cfg.MODEL.DIST_TRAIN:
            pass
        else:
            logger.info(
                "Epoch {} done. Time per batch: {:.3f}[s] Speed: {:.1f}[samples/s]"
                .format(epoch, time_per_batch, train_loader.batch_size / time_per_batch)
            )

        # -------------------------
        # eval
        # -------------------------
        if epoch % eval_period == 0:
            if cfg.MODEL.DIST_TRAIN:
                if dist.get_rank() == 0:
                    model.eval()
                    evaluator.reset()

                    for n_iter, (img1, img2, img3, vid, camid, camids, viewids, img_paths, flare_label) in enumerate(val_loader):
                        with torch.no_grad():
                            img1 = img1.to(device)
                            img2 = img2.to(device)
                            img3 = img3.to(device)
                            target = vid.to(device)
                            camids = camids.to(device)
                            flare_label = flare_label.to(device)

                            # eval 模式下只返回 feat
                            feat = model(img1, img2, img3, target, flare_label=flare_label)

                            if cfg.DATASETS.NAMES == "MSVR310":
                                evaluator.update((feat, vid, camid, viewids, img_paths))
                            else:
                                evaluator.update((feat, vid, camid, img_paths))

                    cmc, mAP, _, _, _, _, _ = evaluator.compute()
                    logger.info("Validation Results - Epoch: {}".format(epoch))
                    logger.info("mAP: {:.1%}".format(mAP))
                    for r in [1, 5, 10]:
                        logger.info("CMC curve, Rank-{:<3}:{:.1%}".format(r, cmc[r - 1]))

                    if mAP >= best_index['mAP']:
                        best_index['mAP'] = mAP
                        best_index['Rank-1'] = cmc[0]
                        best_index['Rank-5'] = cmc[4]
                        best_index['Rank-10'] = cmc[9]
                        torch.save(
                            get_model_state_dict(model),
                            os.path.join(cfg.SAVE_DIR, cfg.MODEL.NAME + 'best.pth')
                        )

                    logger.info("Best mAP: {:.1%}".format(best_index['mAP']))
                    logger.info("Best Rank-1: {:.1%}".format(best_index['Rank-1']))
                    logger.info("Best Rank-5: {:.1%}".format(best_index['Rank-5']))
                    logger.info("Best Rank-10: {:.1%}".format(best_index['Rank-10']))
                    torch.cuda.empty_cache()
                    model.train()
            else:
                model.eval()
                evaluator.reset()

                for n_iter, (img1, img2, img3, vid, camid, camids, viewids, img_paths, flare_label) in enumerate(val_loader):
                    with torch.no_grad():
                        img1 = img1.to(device)
                        img2 = img2.to(device)
                        img3 = img3.to(device)
                        target = vid.to(device)
                        camids = camids.to(device)
                        flare_label = flare_label.to(device)

                        # eval 模式下只返回 feat
                        feat = model(img1, img2, img3, target, flare_label=flare_label)

                        if cfg.DATASETS.NAMES == "MSVR310":
                            evaluator.update((feat, vid, camid, viewids, img_paths))
                        else:
                            evaluator.update((feat, vid, camid, img_paths))

                cmc, mAP, _, _, _, _, _ = evaluator.compute()
                logger.info("Validation Results - Epoch: {}".format(epoch))
                logger.info("mAP: {:.1%}".format(mAP))
                for r in [1, 5, 10]:
                    logger.info("CMC curve, Rank-{:<3}:{:.1%}".format(r, cmc[r - 1]))

                if mAP >= best_index['mAP']:
                    best_index['mAP'] = mAP
                    best_index['Rank-1'] = cmc[0]
                    best_index['Rank-5'] = cmc[4]
                    best_index['Rank-10'] = cmc[9]
                    torch.save(
                        get_model_state_dict(model),
                        os.path.join(cfg.SAVE_DIR, cfg.MODEL.NAME + 'best.pth')
                    )

                logger.info("Best mAP: {:.1%}".format(best_index['mAP']))
                logger.info("Best Rank-1: {:.1%}".format(best_index['Rank-1']))
                logger.info("Best Rank-5: {:.1%}".format(best_index['Rank-5']))
                logger.info("Best Rank-10: {:.1%}".format(best_index['Rank-10']))
                torch.cuda.empty_cache()
                model.train()


def do_inference(cfg,
                 model,
                 val_loader,
                 num_query):
    device = "cuda"
    logger = logging.getLogger("transreid.test")
    logger.info("Enter inferencing")

    evaluator = R1_mAP_eval(num_query, max_rank=50, feat_norm=cfg.TEST.FEAT_NORM, reranking=cfg.TEST.RE_RANKING,cfg=cfg)
    evaluator.reset()

    if device:
        if torch.cuda.device_count() > 1:
            print('Using {} GPUs for inference'.format(torch.cuda.device_count()))
            model = nn.DataParallel(model)
        model.to(device)

    model.eval()

    for n_iter, (img1, img2, img3, vid, camid, camids, viewids, img_paths, flare_label) in enumerate(val_loader):
        with torch.no_grad():
            img1 = img1.to(device)
            img2 = img2.to(device)
            img3 = img3.to(device)
            target = vid.to(device)
            camids = camids.to(device)
            flare_label = flare_label.to(device)

            feat = model(img1, img2, img3, target, flare_label=flare_label)

            if cfg.DATASETS.NAMES == "MSVR310":
                evaluator.update((feat, vid, camid, viewids, img_paths))
            else:
                evaluator.update((feat, vid, camid, img_paths))

    cmc, mAP, _, _, _, _, _ = evaluator.compute()
    logger.info("Validation Results ")
    logger.info("mAP: {:.1%}".format(mAP))
    for r in [1, 5, 10]:
        logger.info("CMC curve, Rank-{:<3}:{:.1%}".format(r, cmc[r - 1]))
    return cmc[0], cmc[4]